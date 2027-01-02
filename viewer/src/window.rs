//! The window: the cloud, what is in the room beside it, and the hand that turns it. What is known of the scan is taken from [`Follow`] once a picture.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::input::mouse::{AccumulatedMouseScroll, MouseScrollUnit};
use bevy::prelude::*;
use bevy::window::{Monitor, PrimaryMonitor, PrimaryWindow, WindowPosition, WindowResolution};
use bevy::winit::{UpdateMode, WinitSettings};
use faf_cloud::{Cloud, CloudFeed, CloudLook, CloudPlugin, CloudView, ColourBy, Cut, Lens};

use crate::feed::Dot;
use crate::follow::{Draws, Follow, Told};
use crate::inside::InsidePlugin;
use crate::layers::{Layers, LayersPlugin};
use crate::panel::{Does, PanelPlugin, Panels, Strip};
use crate::rig::{Rig, Scene, View};
use crate::stills::{Stills, StillsPlugin};
use crate::words::{self, Own};

/// The cards' colours, as the guide's page has them.
const HUES: [[u8; 3]; 6] = [[0x4c, 0x9b, 0xe8], [0xf2, 0xa5, 0x41], [0x5f, 0xc2, 0x7e], [0xe0, 0x65, 0x7a], [0xa9, 0x8b, 0xe0], [0x58, 0xc4, 0xc4]];
/// A dot's tag: the card's number, or nobody's, and whether it was seen little.
const NOBODY: u8 = 127;
const SELDOM: u8 = 128;
/// Of the height so much goes with the ceiling.
const CEILING: f32 = 0.28;
/// What changed longer ago than this is no news, s.
const NEWS_S: f32 = 30.0;
/// Two clicks within this are one that is double, s; a mouse that went further than this between down and up was dragged, px.
const DOUBLE_S: f32 = 0.35;
const STILL_PX: f32 = 5.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Paint {
    #[default]
    Picture,
    Height,
    Age,
    Card,
    /// What is worth another visit.
    Seldom,
}

/// What the person has set.
#[derive(Resource)]
pub struct Desk {
    pub rig: Rig,
    pub paint: Paint,
    pub no_ceiling: bool,
    pub numbers: bool,
    /// The places that are measured between; `None`: nothing is.
    pub measure: Option<Vec<Vec3>>,
}

impl Desk {
    pub fn new(view: View) -> Desk {
        Desk { rig: Rig::new(view), paint: Paint::Picture, no_ceiling: false, numbers: false, measure: None }
    }

    pub fn does(&mut self, what: Does) {
        match what {
            Does::Look(v) => self.rig.go(v),
            Does::Paint(p) => self.paint = p,
            Does::Ceiling => self.no_ceiling ^= true,
            Does::Measure => self.measure = if self.measure.is_some() { None } else { Some(Vec::new()) },
            Does::Numbers => self.numbers ^= true,
        }
    }

    pub fn is_on(&self, what: Does) -> bool {
        match what {
            Does::Look(v) => self.rig.view() == v,
            Does::Paint(p) => self.paint == p,
            Does::Ceiling => self.cut() > 0.0,
            Does::Measure => self.measure.is_some(),
            Does::Numbers => self.numbers,
        }
    }

    /// How much of the height is cut off: from above it always is, or nothing but the ceiling were seen.
    pub fn cut(&self) -> f32 {
        if self.no_ceiling || self.rig.view() == View::Above { CEILING } else { 0.0 }
    }

    /// What the hand is to do next, for a measure.
    pub fn hint(&self) -> Option<&'static str> {
        match self.measure.as_deref()? {
            [] => Some("Click the first place"),
            [_] => Some("Click the second place"),
            _ => None,
        }
    }

    /// The two places that are measured between: while there is no second, that under the mouse.
    pub fn measured(&self, hand: &Hand) -> Option<(Vec3, Vec3)> {
        match self.measure.as_deref()? {
            [a, b] => Some((*a, *b)),
            [a] => hand.over.map(|b| (*a, b)),
            _ => None,
        }
    }

    fn point(&mut self, at: Vec3) {
        if let Some(m) = &mut self.measure {
            if m.len() == 2 {
                m.clear();
            }
            m.push(at);
        }
    }
}

/// The part of the window that the strip leaves, px: the picture has its middle there, though it goes on beneath.
#[derive(Resource, Clone, Copy, PartialEq, Debug)]
pub struct Free(pub Vec2);

/// The mouse.
#[derive(Resource, Default)]
pub struct Hand {
    /// Where the button went down, px, and whether it is dragged since.
    down: Option<(Vec2, bool)>,
    /// Where it was a picture ago.
    was: Option<Vec2>,
    /// When and where it was last clicked.
    clicked: Option<(f32, Vec2)>,
    /// What lies under it while something is measured.
    pub over: Option<Vec3>,
    /// Seconds since it did anything.
    idle: f32,
}

/// The scan as it was when this picture was begun.
#[derive(Resource)]
pub struct Scan {
    follow: Follow,
    pub told: Told,
    pub own: Own,
    /// The room is dark, for it is being walked.
    pub dark: bool,
    lit: Option<bool>,
}

impl Scan {
    pub fn scene(&self, aspect: f32, cut: f32) -> Scene {
        Scene { phone: self.phone(), lens: self.told.state.lens, size: self.told.size, aspect, cut, scale: self.scale() }
    }

    /// How large all of it is beside a room.
    pub fn scale(&self) -> f32 {
        if self.told.thing { 0.22 } else { 1.0 }
    }

    /// The camera of the phone, by the newest frame that has a pose, or by the state where nobody tells of frames.
    pub fn phone(&self) -> Option<(Vec3, Mat3)> {
        // after the walk it is put down
        if !words::walking(&self.told) {
            return None;
        }
        let of_state = || {
            let (at, ahead) = (self.told.state.camera?, self.told.state.ahead?.try_normalize()?);
            let right = ahead.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::X);
            Some((at, Mat3::from_cols(right, ahead.cross(right), ahead)))
        };
        self.told.now.as_ref().and_then(|(n, _)| n.pose).or_else(of_state)
    }
}

pub(crate) struct ToCard(pub(crate) CloudFeed);

impl Draws for ToCard {
    fn put(&self, number: u64, low: Vec3, span: f32, dots: &[Dot], seldom: bool) {
        let tag = |who: u8| who.min(NOBODY) | if seldom { SELDOM } else { 0 };
        self.0.put(number, faf_cloud::Piece { low, span, dots: dots.iter().map(|d| faf_cloud::Dot { at: d.at, normal: d.normal, colour: d.colour, tag: tag(d.who) }).collect() });
    }
    fn clear(&self) {
        self.0.clear();
    }
}

/// What this program was asked for.
#[derive(Default)]
pub struct Asked {
    /// A finished room; else the scan that goes on.
    pub folder: Option<PathBuf>,
    pub room: String,
    pub host: Option<String>,
    /// Whose window it is: it ends when that does; or, `stays`, only while there is no finished room in it.
    pub led: bool,
    pub stays: bool,
    /// Where other programs tell what they want to see in the room.
    pub layers: Vec<String>,
    /// Light or dark whatever the scan does.
    pub lit: Option<bool>,
    pub stills: Option<Stills>,
}

pub fn run(asked: Asked) -> Result<(), String> {
    let cloud = Cloud::default();
    let follow = match &asked.folder {
        Some(f) => Follow::folder(f, &ToCard(cloud.feed()))?,
        None => Follow::live(&asked.room, asked.host.as_deref(), Arc::new(ToCard(cloud.feed()))).map_err(|e| e.to_string())?,
    };
    let layers = Layers::follow(&asked.layers).map_err(|e| e.to_string())?;
    let view = if asked.folder.is_some() { View::Free } else { View::Behind };
    let title = asked.folder.as_ref().and_then(|f| f.file_name()).map_or("EasyScanner: the room as it grows".into(), |f| format!("EasyScanner: {}", f.to_string_lossy()));
    let (mut app, mut cloud) = (App::new(), Some(cloud));
    let place = Place::kept();
    let mut window = Window {
        title,
        // it opens beside the page, and the keys stay where they were
        focused: false,
        // a white bar above it would light the room
        window_theme: Some(bevy::window::WindowTheme::Dark),
        resolution: WindowResolution::new(place.map_or(1180, |p| p.size[0]), place.map_or(940, |p| p.size[1])),
        ..default()
    };
    if let Some(p) = place {
        window.position = WindowPosition::At(IVec2::from(p.at));
    }
    let plugins = DefaultPlugins.build();
    match asked.stills {
        None => {
            app.add_plugins(plugins.set(WindowPlugin { primary_window: Some(window), ..default() })).insert_resource(place.unwrap_or_default()).add_systems(Update, (keep_place, pace));
        }
        Some(stills) => {
            app.add_plugins(plugins.set(WindowPlugin { primary_window: None, exit_condition: bevy::window::ExitCondition::DontExit, ..default() }).disable::<bevy::winit::WinitPlugin>());
            app.add_plugins(bevy::app::ScheduleRunnerPlugin::run_loop(Duration::from_secs_f64(1.0 / 60.0))).add_plugins(StillsPlugin(stills));
        }
    }
    app.add_plugins((FrameTimeDiagnosticsPlugin::default(), CloudPlugin, InsidePlugin, PanelPlugin, LayersPlugin(layers)))
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(Desk::new(view))
        .insert_resource(Scan { follow, told: Told::default(), own: Own::default(), dark: false, lit: asked.lit })
        .init_resource::<Hand>()
        .insert_resource(Free(Vec2::ONE))
        // the feed has z down, the world here has it up
        .add_systems(Startup, move |mut commands: Commands| {
            if let Some(cloud) = cloud.take() {
                commands.spawn((cloud, CloudLook { hide_backs: true, ..default() }, Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::PI))));
            }
            commands.spawn((CloudView::default(), Transform::default(), IsDefaultUiCamera));
        })
        .add_systems(Update, (take, hand.after(Panels), walk, look).chain());
    if asked.led {
        leave_with_who_led(&mut app, asked.stays);
    }
    match app.run() {
        AppExit::Success => Ok(()),
        AppExit::Error(n) => Err(format!("the window ended with {n}")),
    }
}

/// Whoever started it holds its standard input open: when that closes, so does the window.
fn leave_with_who_led(app: &mut App, stays: bool) {
    let over = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let told = over.clone();
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        told.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    let leave = move |scan: Res<Scan>, mut exit: MessageWriter<AppExit>| {
        if over.load(std::sync::atomic::Ordering::Relaxed) && !(stays && scan.told.state.done) {
            exit.write(AppExit::Success);
        }
    };
    // after the scan was looked at: whoever has left before the first picture is known not to have left an empty window
    app.add_systems(Update, leave.after(take));
}

fn take(mut scan: ResMut<Scan>, clouds: Query<&Cloud>, times: Res<DiagnosticsStore>, mut restarts: Local<u32>) {
    scan.told = scan.follow.told();
    scan.dark = scan.lit.map_or(words::walking(&scan.told), |l| !l);
    let pictures = times.get(&FrameTimeDiagnosticsPlugin::FPS).and_then(|d| d.average()).unwrap_or(0.0) as f32;
    if let Some(cloud) = clouds.iter().next() {
        let s = cloud.stats();
        if std::mem::replace(&mut *restarts, s.restarts) != s.restarts {
            scan.follow.hand_over_again(Arc::new(ToCard(cloud.feed())));
        }
        scan.own = Own { pictures, card_ms: s.gpu_ms, card_bytes: s.gpu_bytes, waiting: s.waiting, refused: s.refused, drawn: s.drawn };
    }
}

/// What lies under a place of the window, px.
fn under(at: Vec2, free: Vec2, desk: &Desk, scan: &Scan) -> Option<Vec3> {
    let shot = desk.rig.shot();
    let to = shot.through(Vec2::new(at.x / free.x * 2.0 - 1.0, 1.0 - at.y / free.y * 2.0), free.x / free.y);
    // six pixels wide, whatever the lens
    let near = 6.0 / free.y * 2.0 * (shot.fov / 2.0).tan();
    let below = scan.told.size.filter(|_| desk.cut() > 0.0).map_or(f32::MAX, |s| s.low + s.height * (1.0 - desk.cut()));
    scan.follow.hit(shot.eye, to, near, below)
}

/// The mouse: turned with the left button, moved with the right or the middle one, nearer with the wheel; a double click says what is looked at.
fn hand(
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    buttons: Res<ButtonInput<MouseButton>>,
    wheel: Res<AccumulatedMouseScroll>,
    over: Query<&Interaction>,
    (mut desk, mut hand, scan, free, time): (ResMut<Desk>, ResMut<Hand>, Res<Scan>, Res<Free>, Res<Time<Real>>),
) {
    hand.idle += time.delta_secs();
    let Some(window) = window else { return };
    let (size, Some(at)) = (Vec2::new(window.width(), window.height()), window.cursor_position()) else {
        (hand.down, hand.over, hand.was) = (None, None, None);
        return;
    };
    let on_button = over.iter().any(|i| *i != Interaction::None);
    let any = buttons.get_pressed().next().is_some();
    // by where it is, not by how far the hand moved it: so it is right on another computer's screen too
    let went = at - hand.was.replace(at).unwrap_or(at);
    if any || went != Vec2::ZERO || wheel.delta != Vec2::ZERO {
        hand.idle = 0.0;
    }
    let by = went / size.y.max(1.0);
    if buttons.just_pressed(MouseButton::Left) && !on_button {
        hand.down = Some((at, false));
    }
    if let Some((from, dragged)) = &mut hand.down {
        *dragged |= at.distance(*from) > STILL_PX;
        if *dragged && by != Vec2::ZERO && buttons.pressed(MouseButton::Left) {
            desk.rig.drag(by);
        }
    }
    if (buttons.pressed(MouseButton::Right) || buttons.pressed(MouseButton::Middle)) && by != Vec2::ZERO && !on_button {
        desk.rig.pan(by);
    }
    if wheel.delta.y != 0.0 && !on_button {
        desk.rig.zoom(if wheel.unit == MouseScrollUnit::Line { wheel.delta.y } else { wheel.delta.y / 40.0 });
    }
    if buttons.just_released(MouseButton::Left)
        && let Some((_, false)) = hand.down.take()
    {
        let now = time.elapsed_secs();
        if hand.clicked.take().is_some_and(|(t, p)| now - t < DOUBLE_S && p.distance(at) < STILL_PX) {
            if let Some(p) = under(at, free.0, &desk, &scan) {
                desk.rig.look_at(p);
            }
        } else {
            hand.clicked = Some((now, at));
            if desk.measure.is_some()
                && let Some(p) = under(at, free.0, &desk, &scan)
            {
                desk.point(p);
            }
        }
    }
    if !buttons.pressed(MouseButton::Left) {
        hand.down = None;
    }
    let measures = desk.measure.as_ref().is_some_and(|m| m.len() < 2) && !any && !on_button;
    let seen = if measures { under(at, free.0, &desk, &scan) } else { None };
    hand.over = seen;
}

/// On foot, and the keys that are no button's.
fn walk(keys: Option<Res<ButtonInput<KeyCode>>>, time: Res<Time<Real>>, mut desk: ResMut<Desk>, mut hand: ResMut<Hand>) {
    let Some(keys) = keys else { return };
    let one = |a: [KeyCode; 2], b: [KeyCode; 2]| f32::from(u8::from(keys.any_pressed(a))) - f32::from(u8::from(keys.any_pressed(b)));
    let to = Vec3::new(one([KeyCode::KeyD, KeyCode::ArrowRight], [KeyCode::KeyA, KeyCode::ArrowLeft]), one([KeyCode::KeyW, KeyCode::ArrowUp], [KeyCode::KeyS, KeyCode::ArrowDown]), one([KeyCode::KeyE, KeyCode::PageUp], [KeyCode::KeyQ, KeyCode::PageDown]));
    if to != Vec3::ZERO {
        hand.idle = 0.0;
        desk.rig.walk(to, time.delta_secs().min(0.1));
    }
    if keys.just_pressed(KeyCode::Escape) {
        desk.measure = None;
    }
    if keys.just_pressed(KeyCode::Home) {
        desk.rig.whole();
    }
}

/// The camera to where the rig has it, and the cloud as it is asked for.
fn look(time: Res<Time<Real>>, scan: Res<Scan>, mut desk: ResMut<Desk>, eye: Single<(&mut Transform, &mut Projection, &Camera)>, mut looks: Query<&mut CloudLook>, mut scale: ResMut<UiScale>, strip: Single<&ComputedNode, With<Strip>>, mut free: ResMut<Free>) {
    let (mut at, mut projection, camera) = eye.into_inner();
    let Some(size) = camera.logical_viewport_size().filter(|s| s.x > 1.0 && s.y > 1.0) else { return };
    // the words keep their share of a small window, and do not grow without end in a large one
    let to = (size.y / 1000.0).min(size.x / 1360.0).clamp(0.62, 1.5);
    if (scale.0 - to).abs() > 0.01 {
        scale.0 = to;
    }
    let left = Vec2::new(size.x, (size.y - strip.size().y * strip.inverse_scale_factor() * scale.0).max(0.4 * size.y));
    free.set_if_neq(Free(left));
    let aspect = left.x / left.y;
    let scene = scan.scene(aspect, desk.cut());
    let shot = desk.rig.step(time.delta_secs().min(0.1), &scene);
    *at = Transform { translation: shot.eye, rotation: shot.turn, scale: Vec3::ONE };
    // a lens that looks past the middle of the window, to the middle of what the strip leaves of it
    let f = 0.5 * left.y / (0.5 * shot.fov).tan();
    *projection = Lens { width: size.x as u32, height: size.y as u32, fx: f, fy: f, cx: 0.5 * left.x - 0.5, cy: 0.5 * left.y - 0.5 }.projection(0.03 * scan.scale());
    let (low, high) = scan.told.size.map_or((0.0, 2.5), |s| (s.low, s.high));
    let colour = match desk.paint {
        Paint::Picture => ColourBy::Own,
        Paint::Height => ColourBy::Height { low, high },
        Paint::Age => ColourBy::Age { over_s: NEWS_S },
        Paint::Card | Paint::Seldom => ColourBy::Tag,
    };
    let cut = if desk.cut() > 0.0 { Cut::Plane { normal: Vec3::NEG_Z, at: Vec3::Z * (high - (high - low) * desk.cut()) } } else { Cut::None };
    let tag = |i: u8| match (desk.paint, i & SELDOM != 0, i & NOBODY) {
        (Paint::Seldom, true, _) => [255, 140, 40, 235],
        (Paint::Seldom, false, _) => [96, 104, 112, 200],
        (_, _, NOBODY) => [110, 110, 110, 230],
        (_, _, who) => {
            let [r, g, b] = HUES[usize::from(who) % HUES.len()];
            [r, g, b, 230]
        }
    };
    for mut l in &mut looks {
        // the flash has to outshine it while the room is walked
        let to = CloudLook { colour, cut, light: if scan.dark { 0.8 } else { 1.0 }, hide_backs: true, tags: (0..=255).map(tag).collect(), glow_s: if scan.told.state.done { 0.0 } else { 1.8 }, ..default() };
        l.set_if_neq(to);
    }
}

/// No more pictures than there is something to see in: the card has a room to build.
fn pace(scan: Res<Scan>, desk: Res<Desk>, hand: Res<Hand>, mut winit: ResMut<WinitSettings>) {
    let moves = hand.idle < 1.2 || desk.rig.moves();
    let every = if moves { 1.0 / 60.0 } else if !scan.told.state.done || scan.own.waiting > 0 { 1.0 / 30.0 } else { 0.25 };
    let to = UpdateMode::reactive(Duration::from_secs_f32(every));
    if winit.focused_mode != to {
        (winit.focused_mode, winit.unfocused_mode) = (to, to);
    }
}

/// Where the window stood last, px of the screen: it opens there again.
#[derive(Resource, Clone, Copy, Default, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
struct Place {
    at: [i32; 2],
    size: [u32; 2],
}

impl Place {
    fn file() -> Option<PathBuf> {
        Some(PathBuf::from(std::env::var_os("LOCALAPPDATA").or_else(|| std::env::var_os("HOME"))?).join("EasyScanner").join("window.json"))
    }

    fn kept() -> Option<Place> {
        let p: Place = serde_json::from_slice(&std::fs::read(Self::file()?).ok()?).ok()?;
        (p.size[0] >= 320 && p.size[1] >= 240 && p.at[0].abs() < 20_000 && p.at[1].abs() < 20_000).then_some(p)
    }

    fn keep(&self) {
        if let Some(f) = Self::file()
            && let Some(d) = f.parent()
            && std::fs::create_dir_all(d).is_ok()
            && let Ok(b) = serde_json::to_vec(self)
        {
            let _ = std::fs::write(f, b);
        }
    }
}

/// Whether a hand could take hold of a window at `p`: enough of its upper rim is on one of `screens`, (corner, size).
fn within_reach(p: &Place, screens: &[(IVec2, UVec2)]) -> bool {
    let (left, right) = (p.at[0], p.at[0] + p.size[0] as i32);
    screens.iter().any(|(at, size)| {
        let end = *at + size.as_ivec2();
        right.min(end.x) - left.max(at.x) >= 120 && (at.y - 8..end.y - 40).contains(&p.at[1])
    })
}

/// The first time it goes to the right of the screen, beside the page, and so it does where the screen it stood on is gone; else where the hand put it.
fn keep_place(mut window: Single<&mut Window, With<PrimaryWindow>>, screens: Query<(&Monitor, Has<PrimaryMonitor>)>, mut place: ResMut<Place>, mut first: Local<bool>, time: Res<Time<Real>>, mut since: Local<f32>) {
    if !std::mem::replace(&mut *first, true) {
        let all: Vec<_> = screens.iter().map(|(m, _)| (m.physical_position, UVec2::new(m.physical_width, m.physical_height))).collect();
        // where nobody tells of a screen there is nothing to go by
        let main = screens.iter().find(|(_, main)| *main).or(screens.iter().next());
        if !within_reach(&place, &all)
            && let Some((m, _)) = main
        {
            let (w, h) = (m.physical_width, m.physical_height);
            let size = UVec2::new(w * 45 / 100, h * 86 / 100);
            window.resolution.set_physical_resolution(size.x, size.y);
            window.position = WindowPosition::At(m.physical_position + IVec2::new((w - size.x) as i32 - 8, h as i32 / 24));
        }
        return;
    }
    let WindowPosition::At(at) = window.position else { return };
    let now = Place { at: at.into(), size: [window.resolution.physical_width(), window.resolution.physical_height()] };
    // a window that is put away has no size, and no place on the screen
    if now == *place || now.size[0] < 320 || now.size[1] < 240 || at.x < -20_000 {
        *since = time.elapsed_secs();
        return;
    }
    if time.elapsed_secs() - *since > 1.0 {
        *place = now;
        now.keep();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::made;

    /// The room that is made up, looked at from its middle along x, in a window of 1000 x 800 of which the strip takes 100.
    fn app() -> (App, Entity) {
        struct Nobody;
        impl Draws for Nobody {
            fn put(&self, _: u64, _: Vec3, _: f32, _: &[Dot], _: bool) {}
            fn clear(&self) {}
        }
        let d = std::env::temp_dir().join(format!("easyscanner-hand-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&d).unwrap();
        let grid = made::grid(0.01);
        std::fs::write(d.join("room.json"), made::state(&grid, 7, serde_json::json!({"size_mm": [4000, 3000, 2500]}))).unwrap();
        std::fs::write(d.join("room.bin"), made::cloud(7, &made::room(&grid, 0.0))).unwrap();
        let follow = Follow::folder(&d, &Nobody).unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        let mut app = App::new();
        let told = follow.told();
        let mut desk = Desk::new(View::Free);
        for _ in 0..200 {
            desk.rig.step(0.05, &Scene { phone: None, lens: None, size: told.size, aspect: 1000.0 / 700.0, cut: 0.0, scale: 1.0 });
        }
        app.insert_resource(desk).insert_resource(Scan { follow, told, own: Own::default(), dark: false, lit: None }).insert_resource(Free(Vec2::new(1000.0, 700.0)));
        app.init_resource::<Hand>().init_resource::<ButtonInput<MouseButton>>().init_resource::<AccumulatedMouseScroll>().init_resource::<Time<Real>>().add_systems(Update, hand);
        let w = app.world_mut().spawn((Window { resolution: WindowResolution::new(1000, 800), ..default() }, PrimaryWindow)).id();
        (app, w)
    }

    fn at(app: &mut App, w: Entity, x: f32, y: f32) {
        app.world_mut().get_mut::<Window>(w).unwrap().set_cursor_position(Some(Vec2::new(x, y)));
        app.update();
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
    }

    fn button(app: &mut App, w: Entity, down: bool, x: f32, y: f32) {
        let mut b = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
        if down { b.press(MouseButton::Left) } else { b.release(MouseButton::Left) }
        at(app, w, x, y);
    }

    fn click(app: &mut App, w: Entity, x: f32, y: f32) {
        at(app, w, x, y);
        button(app, w, true, x, y);
        button(app, w, false, x, y);
    }

    fn lies(app: &App, x: f32, y: f32) -> Vec3 {
        under(Vec2::new(x, y), Vec2::new(1000.0, 700.0), app.world().resource::<Desk>(), app.world().resource::<Scan>()).unwrap()
    }

    fn settled(app: &mut App) -> crate::rig::Shot {
        let size = app.world().resource::<Scan>().told.size;
        let mut desk = app.world_mut().resource_mut::<Desk>();
        (0..200).map(|_| desk.rig.step(0.05, &Scene { phone: None, lens: None, size, aspect: 1000.0 / 700.0, cut: 0.0, scale: 1.0 })).last().unwrap()
    }

    #[test]
    fn a_window_whose_screen_is_gone_is_not_opened_there() {
        let (left, main) = ((IVec2::new(-1920, 200), UVec2::new(1920, 1080)), (IVec2::ZERO, UVec2::new(2560, 1440)));
        let on_left = Place { at: [-1500, 260], size: [1152, 900] };
        assert!(within_reach(&on_left, &[main, left]) && !within_reach(&on_left, &[main]));
        // over the edge, but there is something to take hold of; and not
        for (at, reach) in [([2400, 60], true), ([2500, 60], false), ([-900, 60], true), ([-1100, 60], false), ([1400, 1390], true), ([1400, 1430], false), ([1400, -300], false), ([7000, 60], false)] {
            assert_eq!(within_reach(&Place { at, size: [1152, 900] }, &[main]), reach, "{at:?}");
        }
        assert!(!within_reach(&Place::default(), &[main]), "it never stood anywhere");
    }

    #[test]
    fn dragged_it_turns_and_a_click_that_trembles_is_still_one() {
        let (mut app, w) = app();
        let was = settled(&mut app);
        at(&mut app, w, 500.0, 300.0);
        button(&mut app, w, true, 500.0, 300.0);
        at(&mut app, w, 503.0, 301.0);
        assert!(settled(&mut app).turn.angle_between(was.turn) < 1e-3, "three pixels are no drag");
        for i in 1..=10 {
            at(&mut app, w, 500.0 + 20.0 * i as f32, 300.0);
        }
        button(&mut app, w, false, 700.0, 300.0);
        let now = settled(&mut app);
        assert!(now.turn.angle_between(was.turn) > 0.4 && now.eye.distance(was.eye) > 1.0);
        // the hand goes on, and the room does not
        at(&mut app, w, 200.0, 300.0);
        assert!(settled(&mut app).turn.angle_between(now.turn) < 1e-3);
    }

    #[test]
    fn a_double_click_brings_a_place_to_the_middle_and_two_apart_do_not() {
        let (mut app, w) = app();
        let was = settled(&mut app);
        click(&mut app, w, 420.0, 420.0);
        click(&mut app, w, 520.0, 300.0);
        assert!(settled(&mut app).eye.distance(was.eye) < 1e-3);
        app.world_mut().resource_mut::<Hand>().clicked = None;
        let place = lies(&app, 420.0, 420.0);
        click(&mut app, w, 420.0, 420.0);
        click(&mut app, w, 420.0, 420.0);
        let now = settled(&mut app);
        assert!((place - now.eye).normalize().dot(now.ahead()) > 0.9999 && (place.distance(now.eye) - 1.6).abs() < 0.02, "{place} {now:?}");
    }

    #[test]
    fn two_clicks_measure_and_the_third_begins_anew() {
        let (mut app, w) = app();
        app.world_mut().resource_mut::<Desk>().does(Does::Measure);
        assert_eq!(app.world().resource::<Desk>().hint(), Some("Click the first place"));
        let (a, b) = (lies(&app, 450.0, 380.0), lies(&app, 560.0, 330.0));
        click(&mut app, w, 450.0, 380.0);
        at(&mut app, w, 560.0, 330.0);
        let far = |app: &App| app.world().resource::<Desk>().measured(app.world().resource::<Hand>()).map(|(a, b)| a.distance(b));
        assert!((far(&app).unwrap() - a.distance(b)).abs() < 1e-3, "it goes along with the mouse");
        click(&mut app, w, 560.0, 330.0);
        at(&mut app, w, 100.0, 100.0);
        assert!((far(&app).unwrap() - a.distance(b)).abs() < 1e-3 && a.distance(b) > 0.3);
        click(&mut app, w, 500.0, 350.0);
        assert!(app.world().resource::<Desk>().hint() == Some("Click the second place"));
    }
}
