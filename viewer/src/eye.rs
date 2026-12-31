//! The room as the phone would see it, for the phone's own screen (docs/HOSTED.md, "The room over the picture"): no window, but a camera where the phone is, with its lens
//! and a little more on every side, whose pictures go to the phone as a film, by way of the host that has it (docs/REMOTE.md, `GET /eye`, `POST /picture`).
//!
//! A picture is drawn when the phone's place is new, and never without one; until the phone asks for the film the graphics card is not touched. Each is drawn from
//! where the phone will be when it is seen, as fast as it goes now; what is still off then the phone makes up for by itself, with its gyroscope.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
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
use crate::film::{Encoder, From, NEAREST, Pack, THIRD, WIDE};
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

/// So much more than the phone's own picture is drawn, from the middle to each side: what it turns, other than was foreseen, until the picture is seen.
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
        Some(Told { film: v["film"].as_bool()?, ahead_s, seen, at: Some(Instant::now()) })
    }
}

impl PhoneLens {
    /// The ray through a place of its picture, at 1 m.
    fn ray(&self, px: Vec2) -> Vec2 {
        let bent = (px - self.c) / self.f;
        let [k1, k2, p1, p2, k3] = self.bend;
        let mut q = bent;
        for _ in 0..12 {
            let r = q.length_squared();
            let along = 1.0 + r * (k1 + r * (k2 + r * k3));
            let off = Vec2::new(2.0 * p1 * q.x * q.y + p2 * (r + 2.0 * q.x * q.x), p1 * (r + 2.0 * q.y * q.y) + 2.0 * p2 * q.x * q.y);
            q = (bent - off) / along.max(0.2);
        }
        q
    }

    /// A lens that does not bend and sees all this one does, and [`MORE`]: of a picture [`WIDE`], as high as the phone's is.
    fn around(&self) -> Lens {
        let high = (WIDE as f32 * self.size.y / self.size.x / 48.0).round().clamp(4.0, 24.0) as usize * 48;
        let end = self.size - 1.0;
        let reach = (0..=16).map(|i| i as f32 / 16.0).flat_map(|t| [Vec2::new(t * end.x, 0.0), Vec2::new(t * end.x, end.y), Vec2::new(0.0, t * end.y), Vec2::new(end.x, t * end.y)]).fold(Vec2::splat(0.1), |far, px| far.max(self.ray(px).abs()));
        let f = (WIDE as f32 / 2.0 / reach.x).min(high as f32 / 2.0 / reach.y) / MORE;
        Lens { width: WIDE as u32, height: high as u32, fx: f, fy: f, cx: WIDE as f32 / 2.0 - 0.5, cy: high as f32 / 2.0 - 0.5 }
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
}

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Both {
    fn goes_on(&self) -> bool {
        !self.over.load(Ordering::Relaxed)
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
            after = told.seen.as_ref().map_or(after, |s| s.ts_ns);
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
    let post = Get::new(&asked.phone).map_err(|e| e.to_string())?;
    let b = both.clone();
    thread::spawn(move || b.follow(&mut get));
    // the card is not touched before somebody wants to see it
    let first = loop {
        if !both.goes_on() {
            return Ok(());
        }
        let t = both.wait(0);
        if let (true, Some(s)) = (t.film, &t.seen) {
            break s.lens;
        }
    };
    let cloud = Cloud::default();
    let follow = Follow::room(&asked.room, Arc::new(ToCard(cloud.feed()))).map_err(|e| e.to_string())?;
    let (tell, told) = channel();
    let (b, ffmpeg) = (both.clone(), asked.ffmpeg.clone());
    thread::Builder::new().name("film".into()).spawn(move || film(&b, &told, &ffmpeg, post)).map_err(|e| e.to_string())?;

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.build().set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() }).disable::<bevy::winit::WinitPlugin>().disable::<PipelinedRenderingPlugin>())
        .add_plugins(CloudPlugin)
        .insert_resource(ClearColor(Color::NONE))
        // the feed has z down, the room here has it up
        .world_mut()
        .spawn((cloud, CloudLook { hide_backs: true, ..default() }, Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::PI))));
    let mut eye = Camera::put(app.world_mut(), first);
    app.set_runner(move |mut app| {
        while app.plugins_state() == PluginsState::Adding {
            bevy::tasks::tick_global_task_pools_on_main_thread();
        }
        app.finish();
        app.cleanup();
        let (mut had, mut number, mut restarts) = (0, 0, 0);
        while both.goes_on() {
            let t = both.wait(had);
            if let (true, Some(s), Some(at)) = (t.film, &t.seen, t.at)
                && s.ts_ns != had
            {
                had = s.ts_ns;
                if eye.of != s.lens {
                    app.world_mut().despawn(eye.entity);
                    eye = Camera::put(app.world_mut(), s.lens);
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
        AppExit::Success => Ok(()),
        AppExit::Error(n) => Err(format!("it ended with {n}")),
    }
}

/// The camera that stands where the phone is.
struct Camera {
    entity: Entity,
    desk: PictureDesk,
    of: PhoneLens,
    lens: Lens,
}

impl Camera {
    fn put(world: &mut World, of: PhoneLens) -> Camera {
        let lens = of.around();
        let pictures = CloudPictures::new(lens);
        let desk = pictures.desk();
        Camera { entity: world.spawn(pictures).id(), desk, of, lens }
    }
}

/// Lays out what was drawn, has it encoded, and gives it to the host.
fn film(both: &Both, asked: &Receiver<(Asked, PictureDesk)>, ffmpeg: &std::path::Path, post: Get) {
    let mut post = Some(post);
    let mut pack: Option<(Pack, Encoder, Sender<(Asked, [f32; 2])>)> = None;
    let (mut waiting, mut before) = (VecDeque::new(), None::<Instant>);
    while both.goes_on() {
        match asked.recv_timeout(if waiting.is_empty() { Duration::from_millis(200) } else { Duration::from_micros(300) }) {
            Ok(a) => waiting.push_back(a),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
            Err(_) => {}
        }
        let Some((_, desk)) = waiting.back() else { continue };
        let Some(picture) = desk.take() else { continue };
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
            let Some(post) = post.take() else { return };
            match Encoder::start(ffmpeg, w, p.all(), KBIT, KEY_EVERY) {
                Ok((e, units)) => {
                    let (tell, told) = channel();
                    thread::spawn(move || give(units, &told, post));
                    pack = Some((p, e, tell));
                }
                Err(e) => {
                    eprintln!("the phone gets no film: {e}");
                    return;
                }
            }
        }
        let Some((p, encoder, tell)) = &mut pack else { continue };
        let dt = before.replace(picture.asked).map_or(1.0, |b| picture.asked.duration_since(b).as_secs_f32());
        p.lay(&picture.rgba, &picture.depth, From { turn: a.turn, place: a.place, lens: a.lens }, dt);
        let laid = ms(Instant::now());
        let _ = tell.send((a, [drawn, laid]));
        if let Err(e) = encoder.put(&p.nv12) {
            eprintln!("the phone gets no film: the encoder is gone: {e}");
            return;
        }
    }
}

/// From the encoder to the host.
fn give(mut units: crate::film::Units, told: &Receiver<(Asked, [f32; 2])>, mut post: Get) {
    let (mut times, mut number) = (Times::default(), 0);
    while let (Ok(u), Ok((a, [drawn, laid]))) = (units.picture(), told.recv()) {
        let ms = || a.told.elapsed().as_secs_f32() * 1000.0;
        let encoded = ms();
        number += 1;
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
        times.lost += usize::from(!sent);
        times.add([drawn, laid, encoded, ms()]);
    }
}

const _: () = assert!(WIDE.is_multiple_of(16 * THIRD));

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
            assert!(told(more).seen.is_none(), "{more}");
        }
        let t = Told::read(br#"{"film": false, "key": false, "ahead_ms": null, "pose": null}"#).unwrap();
        assert!(!t.film && t.ahead_s.is_none() && t.seen.is_none());
        assert!(Told::read(b"[]").is_none() && Told::read(b"").is_none());
    }

    #[test]
    fn the_picture_shows_all_that_the_phones_shows_and_more() {
        let l = told("").seen.unwrap().lens;
        // the lens and back
        let q = l.ray(Vec2::new(100.0, 900.0));
        let r = q.length_squared();
        let [k1, k2, p1, p2, k3] = l.bend;
        let bent = q * (1.0 + r * (k1 + r * (k2 + r * k3))) + Vec2::new(2.0 * p1 * q.x * q.y + p2 * (r + 2.0 * q.x * q.x), p1 * (r + 2.0 * q.y * q.y) + 2.0 * p2 * q.x * q.y);
        assert!((bent * l.f + l.c).distance(Vec2::new(100.0, 900.0)) < 0.01);
        let a = l.around();
        assert_eq!((a.width, a.height), (1152, 864));
        let mut least = f32::MAX;
        for px in [Vec2::ZERO, Vec2::new(1439.0, 0.0), Vec2::new(0.0, 1079.0), Vec2::new(1439.0, 1079.0), Vec2::new(720.0, 0.0), Vec2::new(0.0, 540.0)] {
            let q = l.ray(px) * a.fx + Vec2::new(a.cx, a.cy);
            for (v, end) in [(q.x, a.width as f32), (q.y, a.height as f32)] {
                least = least.min(v.min(end - v));
            }
        }
        assert!(least > 0.04 * a.height as f32 && least < 0.1 * a.height as f32, "{least}");
    }
}
