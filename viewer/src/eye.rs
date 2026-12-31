//! The room as the phone would see it, for the phone's own screen (docs/HOSTED.md, "The room over the picture"): no window, but a camera where the phone is, with its lens
//! and a little more on every side, whose pictures go to the phone as a film, by way of the host that has it (docs/REMOTE.md, `GET /eye`, `POST /picture`).
//!
//! A picture is drawn when the phone's place is new, and never without one; until the phone asks for the film the graphics card is not touched. Each is drawn from
//! where the phone will be when it is seen, as fast as it goes now; what is still off then the phone makes up for by itself, with its gyroscope.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use bevy::app::PluginsState;
use bevy::math::Affine3A;
use bevy::prelude::*;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::window::ExitCondition;
use easyscanner_stream::message::{Message, Picture};
use faf_cloud::{Cloud, CloudLook, CloudPictures, CloudPlugin, Lens, PictureDesk};
use serde_json::Value;

use crate::feed::json;
use crate::film::{Encoder, From, NEAREST, PIXELS, Pack, THIRD, WIDEST};
use crate::follow::Follow;
use crate::http::Get;
use crate::window::ToCard;

/// What this program was asked for.
pub struct Eye {
    /// The host that has the phone.
    pub phone: String,
    /// Who builds the room.
    pub room: String,
    pub ffmpeg: PathBuf,
    /// It ends when its standard input does.
    pub led: bool,
}

/// So much more than the phone's screen shows is drawn, from the middle to each side: what it turns, other than was foreseen, until the picture is seen.
const MORE: f32 = 1.13;
/// Till the phone tells it: so much later than the frame that its pose is of a picture is seen, s; and what is not believed.
const AHEAD_S: f32 = 0.09;
const FARTHEST_S: f32 = 0.25;
/// The film, kbit a second, and how many pictures from one that can be shown by itself to the next.
const KBIT: usize = 6000;
const KEY_EVERY: usize = 30;
/// Without a new place of the phone the room is still taken in so often, s.
const TAKES_IN: Duration = Duration::from_millis(100);
/// The phone does not show it: so often it is asked whether it does.
const ASKS: Duration = Duration::from_millis(500);

/// Where the phone is, as the host tells it.
#[derive(Clone, Debug, PartialEq)]
struct Seen {
    ts_ns: i64,
    room: u32,
    turn: Quat,
    place: Vec3,
    going: Vec3,
    turning: Vec3,
    lens: PhoneLens,
}

/// The phone's lens, px of its own picture, and how it bends: k1, k2, p1, p2, k3.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PhoneLens {
    size: Vec2,
    f: Vec2,
    c: Vec2,
    bend: [f32; 5],
}

/// What the host said last.
#[derive(Clone, Debug, Default)]
struct Told {
    film: bool,
    ahead_s: Option<f32>,
    /// What the phone's screen shows, as parts of its camera's picture: from, to.
    view: Option<(Vec2, Vec2)>,
    /// The frame its newest pose is of, whether the phone's place is known there or not.
    frame: Option<i64>,
    seen: Option<Seen>,
    /// When it came.
    at: Option<Instant>,
}

fn numbers<const N: usize>(v: &Value) -> Option<[f32; N]> {
    let a: Vec<f32> = v.as_array()?.iter().filter_map(Value::as_f64).map(|x| x as f32).filter(|x| x.is_finite()).collect();
    a.try_into().ok()
}

impl Told {
    fn read(b: &[u8]) -> Option<Told> {
        let v = json(b)?;
        let p = &v["pose"];
        let seen = (|| {
            let l = &p["lens"];
            let n = |k: &str| l[k].as_f64().map(|x| x as f32).filter(|x| x.is_finite());
            let lens = PhoneLens { size: Vec2::new(n("width")?, n("height")?), f: Vec2::new(n("fx")?, n("fy")?), c: Vec2::new(n("cx")?, n("cy")?), bend: numbers(&l["dist"])? };
            let [w, x, y, z] = numbers(&p["turn"])?;
            let known = p["known"] == Value::Bool(true) && lens.f.min_element() > 1.0 && lens.size.min_element() >= 16.0;
            known.then_some(Seen {
                ts_ns: p["ts_ns"].as_i64()?,
                room: p["room"].as_u64()? as u32,
                turn: Quat::from_xyzw(x, y, z, w).normalize(),
                place: numbers(&p["place"])?.into(),
                going: numbers(&p["going"])?.into(),
                turning: numbers(&p["turning"])?.into(),
                lens,
            })
        })();
        let ahead_s = v["ahead_ms"].as_f64().map(|m| m as f32 / 1000.0);
        let view = numbers(&v["view"]).map(|[l, t, r, b]| (Vec2::new(l, t), Vec2::new(r, b))).filter(|(from, to)| from.min_element() > -4.0 && to.max_element() < 5.0 && (to - from).min_element() > 0.1);
        Some(Told { film: v["film"].as_bool()?, ahead_s, view, frame: p["ts_ns"].as_i64(), seen, at: Some(Instant::now()) })
    }
}

impl PhoneLens {
    /// The ray through a place of its picture, at 1 m. Beyond the picture's corners nobody has measured how the lens bends: there it goes on as at that distance from the
    /// middle, as the phone draws it (`RoomView.kt`).
    fn ray(&self, px: Vec2) -> Vec2 {
        let end = self.size - 1.0;
        let corner = [Vec2::ZERO, Vec2::new(end.x, 0.0), Vec2::new(0.0, end.y), end].iter().map(|c| ((c - self.c) / self.f).length()).fold(0.0, f32::max);
        let far = (px - self.c) / self.f;
        let beyond = (far.length() / corner).max(1.0);
        let bent = far / beyond;
        let [k1, k2, p1, p2, k3] = self.bend;
        let mut q = bent;
        for _ in 0..12 {
            let r = q.length_squared();
            let along = 1.0 + r * (k1 + r * (k2 + r * k3));
            let off = Vec2::new(2.0 * p1 * q.x * q.y + p2 * (r + 2.0 * q.x * q.x), p1 * (r + 2.0 * q.y * q.y) + 2.0 * p2 * q.x * q.y);
            q = (bent - off) / along.max(0.2);
        }
        q * beyond
    }

    /// A lens that does not bend and sees all that the phone's screen shows, `view`, and [`MORE`].
    fn around(&self, view: Option<(Vec2, Vec2)>) -> Lens {
        let (from, to) = view.unwrap_or((Vec2::ZERO, Vec2::ONE));
        let (from, to) = (from * self.size - 0.5, to * self.size - 0.5);
        let rays: Vec<Vec2> = (0..=16).map(|i| from.lerp(to, i as f32 / 16.0)).flat_map(|p| [Vec2::new(p.x, from.y), Vec2::new(p.x, to.y), Vec2::new(from.x, p.y), Vec2::new(to.x, p.y)]).map(|px| self.ray(px)).collect();
        let (low, high) = rays.iter().fold((Vec2::MAX, Vec2::MIN), |(a, b), r| (a.min(*r), b.max(*r)));
        let (middle, half) = ((low + high) / 2.0, ((high - low) / 2.0 * MORE).max(Vec2::splat(0.05)));
        // as many pixels as may be in this shape, each side of whole thirds of whole blocks
        let whole = |v: f32, most: usize| ((v / 48.0).round() as usize).clamp(4, most / 48) * 48;
        let w = whole((PIXELS * half.x / half.y).sqrt(), WIDEST);
        let h = whole(w as f32 * half.y / half.x, WIDEST);
        let f = (w as f32 / 2.0 / half.x).min(h as f32 / 2.0 / half.y);
        Lens { width: w as u32, height: h as u32, fx: f, fy: f, cx: w as f32 / 2.0 - 0.5 - middle.x * f, cy: h as f32 / 2.0 - 0.5 - middle.y * f }
    }
}

impl Seen {
    /// Where it is `s` later, as fast as it goes now: camera to room, and the place.
    fn later(&self, s: f32) -> (Quat, Vec3) {
        ((self.turn * Quat::from_scaled_axis(self.turning * s)).normalize(), self.place + self.going * s)
    }
}

/// What the threads have in common.
#[derive(Default)]
struct Both {
    told: Mutex<Told>,
    news: Condvar,
    over: AtomicBool,
    /// Why there is no film any more: the program ends with it, and who began it may begin it anew.
    failed: Mutex<Option<String>>,
}

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Both {
    fn goes_on(&self) -> bool {
        !self.over.load(Ordering::Relaxed)
    }

    fn fail(&self, why: String) {
        held(&self.failed).get_or_insert(why);
        self.over.store(true, Ordering::Relaxed);
    }

    /// Asks the host where the phone is, again and again.
    fn follow(&self, get: &mut Get) {
        let mut after = 0;
        while self.goes_on() {
            let told = match get.get(&format!("/eye?after={after}")) {
                Ok((200, b)) => Told::read(&b),
                _ => None,
            };
            let there = told.is_some();
            let told = told.unwrap_or_default();
            after = told.frame.unwrap_or(after); // of a frame whose place nobody knows too, or the host answers at once for as long as the way is lost
            let film = told.film;
            *held(&self.told) = told;
            self.news.notify_all();
            if !there || !film {
                thread::sleep(ASKS);
            }
        }
    }

    /// What was told last, as soon as it is another frame's than `had`, or after a while.
    fn wait(&self, had: i64) -> Told {
        let t = held(&self.told);
        let (t, _) = self.news.wait_timeout_while(t, TAKES_IN, |t| t.seen.as_ref().is_none_or(|s| s.ts_ns == had)).unwrap_or_else(PoisonError::into_inner);
        t.clone()
    }
}

/// A picture that was asked for, and from where.
struct Asked {
    number: u64,
    ts_ns: i64,
    room: u32,
    turn: Quat,
    place: Vec3,
    lens: Lens,
    /// When the host's word of the phone's place came.
    told: Instant,
}

/// How long each part took, ms, for whoever watches the standard error.
#[derive(Default)]
struct Times {
    rows: Vec<[f32; 4]>,
    since: Option<Instant>,
    lost: usize,
}

impl Times {
    fn add(&mut self, row: [f32; 4]) {
        self.rows.push(row);
        let since = *self.since.get_or_insert_with(Instant::now);
        if since.elapsed() > Duration::from_secs(10) {
            let s = since.elapsed().as_secs_f32();
            let of = |i: usize| {
                let mut v: Vec<f32> = self.rows.iter().map(|r| r[i]).collect();
                v.sort_by(f32::total_cmp);
                format!("{:.1}/{:.1}", v[v.len() / 2], v[(v.len() * 95 / 100).min(v.len() - 1)])
            };
            eprintln!("film  {:.1} a second, {} left out; ms, median/95 %, from the phone's place: drawn {}, laid out {}, encoded {}, with the host {}", self.rows.len() as f32 / s, self.lost, of(0), of(1), of(2), of(3));
            *self = Times::default();
        }
    }
}

pub fn run(asked: Eye) -> Result<(), String> {
    let both = Arc::<Both>::default();
    if asked.led {
        let b = both.clone();
        thread::spawn(move || {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            b.over.store(true, Ordering::Relaxed);
        });
    }
    let mut get = Get::new(&asked.phone).map_err(|e| e.to_string())?;
    let b = both.clone();
    thread::spawn(move || b.follow(&mut get));
    // the card is not touched before somebody wants to see it
    let first = loop {
        if !both.goes_on() {
            return Ok(());
        }
        let t = both.wait(0);
        if let (true, Some(s)) = (t.film, &t.seen) {
            break (s.lens, t.view);
        }
    };
    let asked_for = Instant::now();
    let cloud = Cloud::default();
    let follow = Follow::room(&asked.room, Arc::new(ToCard(cloud.feed()))).map_err(|e| e.to_string())?;
    let (tell, told) = channel();
    let (b, ffmpeg) = (both.clone(), asked.ffmpeg.clone());
    thread::Builder::new().name("film".into()).spawn(move || film(&b, &told, &ffmpeg, &asked.phone, asked_for)).map_err(|e| e.to_string())?;

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.build().set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() }).disable::<bevy::winit::WinitPlugin>().disable::<PipelinedRenderingPlugin>())
        .add_plugins(CloudPlugin)
        .insert_resource(ClearColor(Color::NONE))
        // the feed has z down, the room here has it up; what is new comes in by its cover, and needs no hue of its own beside the real room
        .world_mut()
        .spawn((cloud, CloudLook { hide_backs: true, glow_s: 0.0, ..default() }, Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::PI))));
    let mut eye = Camera::put(app.world_mut(), first);
    let b = both.clone();
    app.set_runner(move |mut app| {
        while app.plugins_state() == PluginsState::Adding {
            bevy::tasks::tick_global_task_pools_on_main_thread();
        }
        app.finish();
        app.cleanup();
        eprintln!("film  asked for; the card is ready {:.1} s later", asked_for.elapsed().as_secs_f32());
        let (mut had, mut number, mut restarts) = (0, 0, 0);
        while both.goes_on() {
            let t = both.wait(had);
            if let (true, Some(s), Some(at)) = (t.film, &t.seen, t.at)
                && s.ts_ns != had
            {
                had = s.ts_ns;
                if eye.of != (s.lens, t.view) {
                    app.world_mut().despawn(eye.entity);
                    eye = Camera::put(app.world_mut(), (s.lens, t.view));
                }
                let (turn, place) = s.later(t.ahead_s.unwrap_or(AHEAD_S).clamp(0.0, FARTHEST_S));
                number += 1;
                eye.desk.ask(number, Lens::transform(Affine3A::from_rotation_translation(turn, place)));
                let _ = tell.send((Asked { number, ts_ns: s.ts_ns, room: s.room, turn, place, lens: eye.lens, told: at }, eye.desk.clone()));
            }
            app.update();
            let mut clouds = app.world_mut().query::<&Cloud>();
            if let Some(c) = clouds.iter(app.world()).next() {
                let now = c.stats().restarts;
                if std::mem::replace(&mut restarts, now) != now {
                    follow.hand_over_again(Arc::new(ToCard(c.feed())));
                }
            }
            if let Some(exit) = app.should_exit() {
                return exit;
            }
        }
        AppExit::Success
    });
    match app.run() {
        AppExit::Success => held(&b.failed).take().map_or(Ok(()), Err),
        AppExit::Error(n) => Err(format!("it ended with {n}")),
    }
}

/// The camera that stands where the phone is.
struct Camera {
    entity: Entity,
    desk: PictureDesk,
    /// The phone's lens and what its screen shows.
    of: (PhoneLens, Option<(Vec2, Vec2)>),
    lens: Lens,
}

impl Camera {
    fn put(world: &mut World, of: (PhoneLens, Option<(Vec2, Vec2)>)) -> Camera {
        let lens = of.0.around(of.1);
        let pictures = CloudPictures::new(lens);
        let desk = pictures.desk();
        Camera { entity: world.spawn(pictures).id(), desk, of, lens }
    }
}

/// Lays out what was drawn, has it encoded, and gives it to the host.
fn film(both: &Both, asked: &Receiver<(Asked, PictureDesk)>, ffmpeg: &std::path::Path, phone: &str, asked_for: Instant) {
    let numbers = Arc::<AtomicU32>::default();
    let mut pack: Option<(Pack, Encoder, Sender<(Asked, [f32; 2])>)> = None;
    let (mut waiting, mut before) = (VecDeque::new(), None::<Instant>);
    while both.goes_on() {
        match asked.recv_timeout(if waiting.is_empty() { Duration::from_millis(200) } else { Duration::from_micros(300) }) {
            Ok(a) => waiting.push_back(a),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
            Err(_) => {}
        }
        let Some((_, desk)) = waiting.back() else { continue };
        // where the encoder held this up, as when it starts on a busy card, what is old by now is not worth its time
        let Some(picture) = std::iter::from_fn(|| desk.take()).last() else { continue };
        // of those asked for faster than drawn only the newest is
        while waiting.front().is_some_and(|(a, _)| a.number < picture.number) {
            waiting.pop_front();
        }
        let Some((a, _)) = waiting.pop_front() else { continue };
        let ms = |t: Instant| t.duration_since(a.told).as_secs_f32() * 1000.0;
        let drawn = ms(picture.done);
        let (w, h) = (a.lens.width as usize, a.lens.height as usize);
        if pack.as_ref().is_none_or(|p| (p.0.w, p.0.h) != (w, h)) {
            let p = Pack::new(w, h);
            match Encoder::start(ffmpeg, w, p.all(), KBIT, KEY_EVERY).and_then(|e| Ok((e, Get::new(phone)?))) {
                Ok(((e, units), post)) => {
                    let ((tell, told), numbers) = (channel(), numbers.clone());
                    eprintln!("film  {w} x {h}; the first picture {:.1} s after it was asked for", asked_for.elapsed().as_secs_f32());
                    thread::spawn(move || give(units, &told, post, &numbers, asked_for));
                    before = None;
                    pack = Some((p, e, tell));
                }
                Err(e) => return both.fail(format!("the phone gets no film: {e}")),
            }
        }
        let Some((p, encoder, tell)) = &mut pack else { continue };
        let dt = before.replace(picture.asked).map_or(1.0, |b| picture.asked.duration_since(b).as_secs_f32());
        p.lay(&picture.rgba, &picture.depth, From { turn: a.turn, place: a.place, lens: a.lens }, dt);
        let laid = ms(Instant::now());
        let _ = tell.send((a, [drawn, laid]));
        if let Err(e) = encoder.put(&p.nv12) {
            return both.fail(format!("the phone gets no film: the encoder is gone: {e}"));
        }
    }
}

/// From the encoder to the host.
fn give(mut units: crate::film::Units, told: &Receiver<(Asked, [f32; 2])>, mut post: Get, numbers: &AtomicU32, asked_for: Instant) {
    let (mut times, mut first) = (Times::default(), true);
    while let (Ok(u), Ok((a, [drawn, laid]))) = (units.picture(), told.recv()) {
        let ms = || a.told.elapsed().as_secs_f32() * 1000.0;
        let encoded = ms();
        let number = numbers.fetch_add(1, Ordering::Relaxed) + 1;
        let [x, y, z, w] = a.turn.to_array();
        let m = Message::Picture(Picture {
            flags: if u.key { Picture::KEY } else { 0 },
            number,
            ts_ns: a.ts_ns,
            room: a.room,
            turn: [w, x, y, z],
            place: a.place.to_array(),
            size: [a.lens.width, a.lens.height],
            lens: [a.lens.fx, a.lens.fy, a.lens.cx, a.lens.cy],
            nearest: NEAREST,
            data: u.data,
        });
        let mut body = Vec::with_capacity(m.payload_len());
        m.write_payload(&mut body);
        let sent = matches!(post.post("/picture", &body), Ok((200, b)) if json(&b).is_some_and(|v| v["sent"] == Value::Bool(true)));
        if std::mem::take(&mut first) {
            eprintln!("film  the encoder's first picture {:.1} s after it was asked for", asked_for.elapsed().as_secs_f32());
        }
        times.lost += usize::from(!sent);
        times.add([drawn, laid, encoded, ms()]);
    }
}

const _: () = assert!(WIDEST.is_multiple_of(16 * THIRD));

#[cfg(test)]
mod tests {
    use super::*;

    fn told(more: &str) -> Told {
        Told::read(
            format!(
                r#"{{"film": true, "key": false, "ahead_ms": 80.0, "pose": {{"ts_ns": 7, "known": true, "room": 4000000000, "turn": [1, 0, 0, 0], "place": [1, 2, 3], "going": [0.5, 0, 0], "turning": [0, 0, 1],
                "lens": {{"width": 1440, "height": 1080, "fx": 1100, "fy": 1090, "cx": 719.5, "cy": 539.5, "dist": [0.1, -0.2, 0.001, -0.001, 0.05]}}{more}}}}}"#
            )
            .as_bytes(),
        )
        .unwrap()
    }

    #[test]
    fn the_phones_place_is_read_and_moved_on() {
        let t = told("");
        let s = t.seen.unwrap();
        assert!(t.film && t.ahead_s == Some(0.08) && s.ts_ns == 7 && s.room == 4_000_000_000);
        let (turn, place) = s.later(0.1);
        assert!(place.distance(Vec3::new(1.05, 2.0, 3.0)) < 1e-6 && turn.angle_between(Quat::from_rotation_z(0.1)) < 1e-3);
        // lost, or not told so that it could be drawn: nothing is
        for more in [r#", "known": false"#, r#", "place": [1, null, 3]"#, r#", "lens": {}"#, r#", "turn": [1, 0, 0]"#] {
            let t = told(more);
            assert!(t.seen.is_none() && t.frame == Some(7), "{more}");
        }
        let t = Told::read(br#"{"film": false, "key": false, "ahead_ms": null, "pose": null}"#).unwrap();
        assert!(!t.film && t.ahead_s.is_none() && t.seen.is_none() && t.frame.is_none());
        assert!(Told::read(b"[]").is_none() && Told::read(b"").is_none());
    }

    #[test]
    fn the_picture_shows_all_that_the_screen_shows_and_more() {
        let l = told("").seen.unwrap().lens;
        // the lens and back
        let bent = |q: Vec2| {
            let r = q.length_squared();
            let [k1, k2, p1, p2, k3] = l.bend;
            q * (1.0 + r * (k1 + r * (k2 + r * k3))) + Vec2::new(2.0 * p1 * q.x * q.y + p2 * (r + 2.0 * q.x * q.x), p1 * (r + 2.0 * q.y * q.y) + 2.0 * p2 * q.x * q.y)
        };
        assert!((bent(l.ray(Vec2::new(100.0, 900.0))) * l.f + l.c).distance(Vec2::new(100.0, 900.0)) < 0.01);
        // beyond the picture it goes on without a step, whatever the numbers would do there
        let (a, b) = (l.ray(Vec2::new(-1.0, -1.0)), l.ray(Vec2::new(1.0, 1.0)));
        assert!(a.distance(b) < 0.004 && l.ray(Vec2::new(-400.0, 540.0)).x < l.ray(Vec2::new(-200.0, 540.0)).x);
        // the phone's own picture, and a long screen that shows more above and below; the phone lies on its side in it
        for (view, size) in [(None, (1296, 960)), (Some((Vec2::new(-0.29, 0.0), Vec2::new(1.29, 1.0))), (1632, 768))] {
            let a = l.around(view);
            assert_eq!((a.width, a.height), size);
            let (from, to) = view.unwrap_or((Vec2::ZERO, Vec2::ONE));
            let mut least = f32::MAX;
            for (x, y) in [(from.x, from.y), (to.x, from.y), (from.x, to.y), (to.x, to.y), (0.5, from.y), (0.5, to.y), (from.x, 0.5), (to.x, 0.5)] {
                let q = l.ray(Vec2::new(x, y) * l.size - 0.5) * a.fx + Vec2::new(a.cx, a.cy);
                least = [q.x / a.width as f32, 1.0 - q.x / a.width as f32, q.y / a.height as f32, 1.0 - q.y / a.height as f32].into_iter().fold(least, f32::min);
            }
            assert!(least > 0.04 && least < 0.1, "{least}");
        }
        assert_eq!(told(r#", "x": 0"#).view, None);
        let t = Told::read(br#"{"film": true, "view": [-0.25, 0, 1.25, 1], "pose": null}"#).unwrap();
        assert_eq!(t.view, Some((Vec2::new(-0.25, 0.0), Vec2::new(1.25, 1.0))));
        for odd in ["[0, 0, 0, 1]", "[-9, 0, 1, 1]", "[0, 0, 1]"] {
            assert!(Told::read(format!(r#"{{"film": true, "view": {odd}, "pose": null}}"#).as_bytes()).unwrap().view.is_none(), "{odd}");
        }
    }
}
