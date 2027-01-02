//! Where the room is looked at from: with the phone, from behind it, freely, from above; and the way from one to the next. The world is m, z up.

use std::f32::consts::{FRAC_PI_2, PI};

use bevy::math::{Mat3, Quat, Vec2, Vec3};

use crate::feed::Eye;
use crate::room::Size;

/// How far the window sees from top to bottom, but for the phone's own view.
const FOV: f32 = 0.9;
/// How long the way from one view to another takes, s.
const PASSAGE: f32 = 0.9;
/// Hands tremble: what follows the phone is this slow, s: its own view, the place behind it, and which way that looks.
const SLOW: [f32; 3] = [0.12, 0.45, 0.9];
/// The place behind the phone: so far back, so high above it, and what is looked at so far before it, m.
const BEHIND: [f32; 3] = [1.7, 0.75, 0.9];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum View {
    Phone,
    Behind,
    #[default]
    Free,
    Above,
}

/// A camera as Bevy has them: it looks along its own -z, y is up in the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub eye: Vec3,
    pub turn: Quat,
    /// From top to bottom, radians.
    pub fov: f32,
}

impl Shot {
    pub fn to(eye: Vec3, at: Vec3, up: Vec3, fov: f32) -> Shot {
        let back = (eye - at).try_normalize().unwrap_or(Vec3::X);
        let right = up.cross(back).try_normalize().unwrap_or_else(|| back.any_orthonormal_vector());
        Shot { eye, turn: Quat::from_mat3(&Mat3::from_cols(right, back.cross(right), back)), fov }
    }

    pub fn ahead(&self) -> Vec3 {
        self.turn * Vec3::NEG_Z
    }

    /// The way a place of the picture is looked at along: `at` from -1 to 1, right and up.
    pub fn through(&self, at: Vec2, aspect: f32) -> Vec3 {
        let t = (self.fov / 2.0).tan();
        (self.turn * Vec3::new(at.x * t * aspect, at.y * t, -1.0)).normalize()
    }
}

/// What there is to look at.
#[derive(Clone, Copy, Debug)]
pub struct Scene {
    /// The camera of the phone: where it is, and its axes, x right, y down, z ahead.
    pub phone: Option<(Vec3, Mat3)>,
    pub lens: Option<Eye>,
    pub size: Option<Size>,
    /// The window's width over its height.
    pub aspect: f32,
    /// How much of the height is cut off at the top, 0 to 1.
    pub cut: f32,
    /// How large what is scanned is beside a room, 1: a thing on a table is seen from nearer.
    pub scale: f32,
}

/// Round a place, from so far.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Orbit {
    at: Vec3,
    /// Where the eye is, as seen from there: round the z axis, and up.
    round: f32,
    up: f32,
    far: f32,
}

impl Orbit {
    fn shot(&self) -> Shot {
        let to = Vec3::new(self.up.cos() * self.round.cos(), self.up.cos() * self.round.sin(), self.up.sin());
        Shot::to(self.at + to * self.far, self.at, Vec3::Z, FOV)
    }

    fn from(shot: &Shot, far: f32) -> Orbit {
        let to = -shot.ahead();
        Orbit { at: shot.eye - to * far, round: to.y.atan2(to.x), up: to.z.clamp(-1.0, 1.0).asin().clamp(-1.5, 1.5), far }
    }
}

/// The share of the way that is gone in `dt` by what follows with a delay of `slow`.
fn share(dt: f32, slow: f32) -> f32 {
    1.0 - (-dt / slow).exp()
}

pub struct Rig {
    view: View,
    now: Shot,
    /// Where the camera was when the view was changed, and how long ago.
    from: Option<(Shot, f32)>,
    orbit: Orbit,
    goal: Orbit,
    /// Nobody has turned it yet: it goes along with the size of the room.
    untouched: bool,
    /// The phone, its trembling taken out: its own view, and the place and the direction for the view from behind.
    own: Option<(Vec3, Quat)>,
    behind: Option<(Vec3, Vec2)>,
    /// By how many quarters its picture is turned for up to be up.
    quarters: i32,
    /// From above: moved aside by, and nearer by.
    aside: Vec2,
    nearer: f32,
    scale: f32,
    /// Since the phone was somewhere else all at once, s.
    since_jump: f32,
}

impl Rig {
    pub fn new(view: View) -> Rig {
        let orbit = Orbit { at: Vec3::new(0.0, 0.0, 0.8), round: -0.9, up: 0.9, far: 7.0 };
        Rig { view, now: orbit.shot(), from: None, orbit, goal: orbit, untouched: true, own: None, behind: None, quarters: 0, aside: Vec2::ZERO, nearer: 1.0, scale: 1.0, since_jump: f32::MAX }
    }

    pub fn view(&self) -> View {
        self.view
    }

    pub fn shot(&self) -> Shot {
        self.now
    }

    pub fn go(&mut self, view: View) {
        if view == self.view {
            return;
        }
        (self.from, self.view) = (Some((self.now, 0.0)), view);
        (self.aside, self.nearer) = (Vec2::ZERO, 1.0);
    }

    /// From a view that follows something to one that stays where it is just now, so that a hand can turn it.
    fn free(&mut self) {
        if self.view != View::Free {
            self.orbit = Orbit::from(&self.now, self.scale * if self.view == View::Phone { 1.5 } else { 2.5 });
            self.goal = self.orbit;
            (self.view, self.untouched) = (View::Free, false);
            self.from = Some((self.now, 0.0));
        }
        self.untouched = false;
    }

    /// Turned by the mouse, in heights of the window.
    pub fn drag(&mut self, by: Vec2) {
        self.free();
        self.goal.round -= by.x * 3.2;
        self.goal.up = (self.goal.up + by.y * 2.6).clamp(-1.5, 1.5);
    }

    /// Moved along the picture: what is under the mouse stays there.
    pub fn pan(&mut self, by: Vec2) {
        if self.view == View::Above {
            self.aside += Vec2::new(-by.x, by.y) * self.now.eye.z.max(1.0) * FOV;
            return;
        }
        self.free();
        let k = 2.0 * (FOV / 2.0).tan() * self.goal.far;
        self.goal.at += self.now.turn * Vec3::new(-by.x * k, by.y * k, 0.0);
    }

    /// `by`: 1, a notch of the wheel nearer.
    pub fn zoom(&mut self, by: f32) {
        if self.view == View::Above {
            self.nearer = (self.nearer * (-0.12 * by).exp()).clamp(0.15, 2.0);
            return;
        }
        self.free();
        self.goal.far = (self.goal.far * (-0.12 * by).exp()).clamp(0.05, 40.0);
    }

    /// On foot: `to` right, ahead and up, each -1 to 1, for `dt`.
    pub fn walk(&mut self, to: Vec3, dt: f32) {
        if to == Vec3::ZERO {
            return;
        }
        self.free();
        let ahead = self.now.ahead().truncate().normalize_or(Vec2::from_angle(self.goal.round + PI));
        let right = Vec2::new(ahead.y, -ahead.x);
        self.goal.at += ((right * to.x + ahead * to.y).extend(to.z)) * dt * (0.7 * self.goal.far).clamp(0.8, 6.0);
    }

    /// Turns to a place somebody pointed at, and goes nearer where it is far.
    pub fn look_at(&mut self, at: Vec3) {
        let far = self.now.eye.distance(at);
        self.free();
        self.orbit = Orbit { far, ..Orbit::from(&self.now, far) };
        self.goal = Orbit { at, far: far.min(1.6 * self.scale), ..self.orbit };
        self.from = None;
    }

    /// All of the room, as at the beginning.
    pub fn whole(&mut self) {
        self.go(View::Free);
        (self.untouched, self.orbit) = (true, Orbit::from(&self.now, self.orbit.far));
    }

    /// Whether the next picture will be another though nothing new comes.
    pub fn moves(&self) -> bool {
        let (a, b) = (&self.orbit, &self.goal);
        self.from.is_some() || self.view == View::Free && (a.at.distance(b.at) > 1e-3 * b.far || (a.round - b.round).abs() + (a.up - b.up).abs() > 1e-3 || (a.far / b.far - 1.0).abs() > 1e-3)
    }

    /// `dt` later. -> where it is looked from then
    pub fn step(&mut self, dt: f32, scene: &Scene) -> Shot {
        self.follow(dt, scene);
        self.scale = scene.scale;
        if self.untouched && let Some(s) = scene.size {
            let half = 0.5 * Vec3::new(s.length, s.width, s.height).length();
            self.goal = Orbit { at: s.middle, far: (half / (FOV / 2.0).sin() / (1.05 * scene.aspect).min(1.0) * 0.8).max(scene.scale), round: s.turn - 1.0, up: 0.85 };
        }
        let k = share(dt, 0.12);
        let o = &mut self.orbit;
        o.at = o.at.lerp(self.goal.at, k);
        o.round += (self.goal.round - o.round) * k;
        o.up += (self.goal.up - o.up) * k;
        o.far *= (self.goal.far / o.far).powf(k);
        let to = match self.view {
            View::Phone => self.of_phone(scene),
            View::Behind => self.of_behind(scene.scale),
            View::Free => Some(self.orbit.shot()),
            View::Above => self.of_above(scene),
        };
        // with nothing to follow it stays where it is
        let to = to.unwrap_or(self.now);
        self.now = match &mut self.from {
            Some((from, gone)) => {
                *gone += dt / PASSAGE;
                let s = gone.clamp(0.0, 1.0);
                let s = s * s * s * (s * (6.0 * s - 15.0) + 10.0);
                Shot { eye: from.eye.lerp(to.eye, s), turn: from.turn.slerp(to.turn, s), fov: from.fov + (to.fov - from.fov) * s }
            }
            None => to,
        };
        self.from = self.from.filter(|(_, gone)| *gone < 1.0);
        self.now
    }

    fn follow(&mut self, dt: f32, scene: &Scene) {
        let Some((place, axes)) = scene.phone else { return };
        // up in its picture: the phone's camera lies on its side when the phone stands. A quarter is changed only when it is plainly another
        let up = axes.transpose() * Vec3::Z;
        if up.truncate().length() > 0.35 {
            let lean = up.x.atan2(-up.y) / FRAC_PI_2;
            if (lean - self.quarters as f32 + 2.0).rem_euclid(4.0) - 2.0 > 0.62 || (lean - self.quarters as f32 + 2.0).rem_euclid(4.0) - 2.0 < -0.62 {
                self.quarters = lean.round() as i32;
            }
        }
        let turn = Quat::from_mat3(&Mat3::from_cols(axes.x_axis, -axes.y_axis, -axes.z_axis)) * Quat::from_rotation_z(-self.quarters as f32 * FRAC_PI_2);
        // it went on somewhere else, and there is no way to be followed: it is there at once. But not again and again, or the picture flickered
        self.since_jump += dt;
        let jumps = self.own.is_none_or(|(p, _)| p.distance(place) >= 1.0) && self.since_jump > 1.0;
        if jumps {
            self.since_jump = 0.0;
        }
        self.own = Some(match self.own {
            Some((p, t)) if !jumps => (p.lerp(place, share(dt, SLOW[0])), t.slerp(turn, share(dt, SLOW[0]))),
            _ => (place, turn),
        });
        let flat = axes.z_axis.truncate();
        self.behind = Some(match self.behind {
            Some((p, d)) => {
                let d = if flat.length() > 0.3 { d.lerp(flat.normalize(), share(dt, SLOW[2])).normalize_or(d) } else { d };
                (p.lerp(place, share(dt, SLOW[1])), d)
            }
            None => (place, flat.normalize_or(Vec2::X)),
        });
    }

    fn of_phone(&self, scene: &Scene) -> Option<Shot> {
        let (eye, turn) = self.own?;
        let (x, y) = self.frame(scene);
        // all of its picture is in the window, with a little about it
        Some(Shot { eye, turn, fov: 2.0 * (1.08 * y.max(x / scene.aspect)).atan() })
    }

    /// Half the phone's picture as it stands in its own view, across and up, at a distance of 1.
    pub fn frame(&self, scene: &Scene) -> (f32, f32) {
        let (x, y) = scene.lens.map_or((0.67, 0.5), |l| (0.5 * l.width / l.fx, 0.5 * l.height / l.fy));
        if self.quarters % 2 == 0 { (x, y) } else { (y, x) }
    }

    fn of_behind(&self, scale: f32) -> Option<Shot> {
        let (place, ahead) = self.behind?;
        let [back, above, before] = BEHIND.map(|m| m * scale);
        Some(Shot::to(place - (back * ahead).extend(-above), place + (before * ahead).extend(-0.1 * scale), Vec3::Z, FOV * 1.1))
    }

    fn of_above(&self, scene: &Scene) -> Option<Shot> {
        let s = scene.size?;
        // the longer side along the longer side of the window
        let turn = if scene.aspect >= 1.0 { s.turn } else { s.turn + FRAC_PI_2 };
        // of the two ways round that by which the board's y is rather up
        let across = Vec2::from_angle(turn);
        let up = if across.perp().y >= 0.0 { across.perp() } else { -across.perp() };
        let right = Vec2::new(up.y, -up.x);
        let (wide, high) = if scene.aspect >= 1.0 { (s.length, s.width) } else { (s.width, s.length) };
        // what is highest is nearest, and is to be in the picture too
        let top = s.low + s.height * (1.0 - scene.cut);
        let far = (high.max(wide / scene.aspect) / 2.0 * 1.12 / (FOV / 2.0).tan()).max(0.3);
        let at = s.middle.truncate() + right * self.aside.x + up * self.aside.y;
        let eye = at.extend(top + far * self.nearer);
        Some(Shot { eye, turn: Quat::from_mat3(&Mat3::from_cols(right.extend(0.0), up.extend(0.0), Vec3::Z)), fov: FOV })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LENS: Eye = Eye { width: 1440.0, height: 1080.0, fx: 1080.0, fy: 1080.0, cx: 719.5, cy: 539.5 };

    fn scene() -> Scene {
        // it looks along +x and stands: the right of its picture is down
        let axes = Mat3::from_cols(Vec3::NEG_Z, Vec3::Y, Vec3::X);
        let size = Size { length: 4.0, width: 3.0, height: 2.5, middle: Vec3::new(1.0, 2.0, 1.25), low: 0.0, high: 2.5, turn: 0.3 };
        Scene { phone: Some((Vec3::new(0.5, 0.0, 1.4), axes)), lens: Some(LENS), size: Some(size), aspect: 1.6, cut: 0.28, scale: 1.0 }
    }

    /// Where a place is in the picture, -1 to 1, right and up.
    fn seen(shot: &Shot, p: Vec3, aspect: f32) -> Vec3 {
        let q = shot.turn.inverse() * (p - shot.eye);
        let t = (shot.fov / 2.0).tan();
        Vec3::new(q.x / -q.z / t / aspect, q.y / -q.z / t, -q.z)
    }

    fn settled(rig: &mut Rig, s: &Scene) -> Shot {
        (0..600).map(|_| rig.step(1.0 / 60.0, s)).last().unwrap()
    }

    #[test]
    fn with_the_phone_it_sees_what_the_phone_sees_and_up_is_up() {
        let (mut rig, s) = (Rig::new(View::Phone), scene());
        let shot = settled(&mut rig, &s);
        assert!(shot.eye.distance(Vec3::new(0.5, 0.0, 1.4)) < 1e-3 && shot.ahead().distance(Vec3::X) < 1e-3);
        assert!((shot.turn * Vec3::Y).distance(Vec3::Z) < 1e-3, "{}", shot.turn * Vec3::Y);
        // the corners of the phone's picture, 1440 across, which stand up: 0.667 up, 0.5 aside
        for (y, z) in [(0.5, 0.667), (-0.5, 0.667), (0.5, -0.667), (-0.5, -0.667)] {
            let q = seen(&shot, shot.eye + Vec3::new(1.0, y, z), s.aspect);
            assert!(q.x.abs() < 1.0 && q.y.abs() < 1.0 && q.y.abs() > 0.9, "{q}");
        }
    }

    #[test]
    fn a_trembling_hand_does_not_turn_the_picture_round() {
        let (mut rig, mut s) = (Rig::new(View::Phone), scene());
        settled(&mut rig, &s);
        let axes = s.phone.unwrap().1;
        for i in 0..200 {
            // it leans by up to 50 degrees, across the 45 between two quarters
            let lean = 0.85 * (i as f32 * 0.3).sin();
            s.phone = Some((Vec3::new(0.5, 0.0, 1.4), Mat3::from_axis_angle(Vec3::X, lean) * axes));
            let shot = rig.step(1.0 / 60.0, &s);
            assert!((shot.turn * Vec3::Y).z > 0.5, "{i}");
        }
    }

    #[test]
    fn where_the_phone_is_told_now_here_now_there_the_picture_does_not_jump_each_time() {
        let (mut rig, mut s) = (Rig::new(View::Phone), scene());
        let was = settled(&mut rig, &s);
        s.phone.as_mut().unwrap().0 += Vec3::new(3.0, 0.0, 0.0);
        assert!((rig.step(1.0 / 60.0, &s).eye.x - was.eye.x - 3.0).abs() < 1e-3, "once it is there at once");
        let (mut jumps, mut last) = (0, rig.shot().eye);
        for i in 0..300 {
            s.phone.as_mut().unwrap().0.x = if i % 4 < 2 { 0.5 } else { 3.5 };
            let eye = rig.step(1.0 / 60.0, &s).eye;
            jumps += i32::from(eye.distance(last) > 1.0);
            last = eye;
        }
        assert!(jumps <= 5, "{jumps} in 5 s");
    }

    #[test]
    fn from_behind_the_phone_is_before_the_eye_and_what_it_looks_at_too() {
        let (mut rig, s) = (Rig::new(View::Behind), scene());
        let shot = settled(&mut rig, &s);
        for p in [Vec3::new(0.5, 0.0, 1.4), Vec3::new(2.0, 0.0, 1.4)] {
            let q = seen(&shot, p, s.aspect);
            assert!(q.z > 1.0 && q.x.abs() < 0.05 && q.y.abs() < 0.6, "{q}");
        }
    }

    #[test]
    fn from_above_all_of_the_room_is_in_the_window_whichever_way_that_stands() {
        for aspect in [0.6, 1.0, 1.9] {
            let (mut rig, s) = (Rig::new(View::Above), Scene { aspect, ..scene() });
            let shot = settled(&mut rig, &s);
            assert!(shot.ahead().distance(Vec3::NEG_Z) < 1e-3);
            let (z, mut most) = (s.size.unwrap(), 0.0f32);
            for (a, b) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                let flat = Vec2::from_angle(z.turn) * a * z.length / 2.0 + Vec2::from_angle(z.turn).perp() * b * z.width / 2.0;
                let q = seen(&shot, (z.middle.truncate() + flat).extend(1.8), aspect);
                assert!(q.x.abs() < 1.0 && q.y.abs() < 1.0, "{aspect}: {q}");
                most = most.max(q.x.abs()).max(q.y.abs());
            }
            assert!(most > 0.8, "{aspect}: it fills the window, {most}");
        }
    }

    #[test]
    fn it_goes_from_one_view_to_the_next_without_a_jump() {
        let (mut rig, s) = (Rig::new(View::Free), scene());
        let mut was = settled(&mut rig, &s);
        for view in [View::Phone, View::Above, View::Behind, View::Free] {
            rig.go(view);
            let far = was.eye.distance({
                let mut other = Rig::new(view);
                settled(&mut other, &s).eye
            });
            for _ in 0..120 {
                let now = rig.step(1.0 / 60.0, &s);
                assert!(now.eye.distance(was.eye) < 0.06 * far + 0.01 && now.turn.angle_between(was.turn) < 0.12, "{view:?}: {} {}", now.eye.distance(was.eye), now.turn.angle_between(was.turn));
                was = now;
            }
        }
    }

    #[test]
    fn what_was_pointed_at_comes_to_the_middle_and_a_hand_that_turns_takes_over() {
        let (mut rig, s) = (Rig::new(View::Above), scene());
        settled(&mut rig, &s);
        let at = Vec3::new(1.5, 2.5, 0.7);
        rig.look_at(at);
        let shot = settled(&mut rig, &s);
        let q = seen(&shot, at, s.aspect);
        assert!(rig.view() == View::Free && q.x.abs() < 0.01 && q.y.abs() < 0.01 && (q.z - 1.6).abs() < 0.01, "{q}");
        rig.go(View::Behind);
        let was = settled(&mut rig, &s);
        rig.drag(Vec2::new(0.001, 0.0));
        let now = rig.step(1.0 / 60.0, &s);
        assert!(rig.view() == View::Free && now.eye.distance(was.eye) < 0.02 && now.turn.angle_between(was.turn) < 0.05);
    }
}
