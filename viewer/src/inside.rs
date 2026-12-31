//! What is in the room beside the cloud, in lines: the phone as a small camera with what it sees, the way it went, what the laser's line lies on just now, and what
//! is measured. The phone and the line are drawn over everything: where they are matters more than what stands before them.

use std::time::Duration;

use bevy::prelude::*;

use crate::panel::{Ink, Panels};
use crate::rig::View;
use crate::window::{Desk, Hand, Scan};

/// Half the phone's picture side and its own, m; how far its cone reaches.
const PHONE: Vec2 = Vec2::new(0.080, 0.038);
const CONE: f32 = 0.42;
/// Where the laser's line jumps further than this it goes on on another thing, m; where the way does, it was lost between.
const JUMP: f32 = 0.06;
const GAP: f32 = 0.4;
/// A line older than this is not where it falls now.
const STALE: Duration = Duration::from_millis(500);

/// Over everything.
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct Over;
/// Hidden by what stands before it.
#[derive(Default, Reflect, GizmoConfigGroup)]
struct Among;

pub struct InsidePlugin;

impl Plugin for InsidePlugin {
    fn build(&self, app: &mut App) {
        app.init_gizmo_group::<Over>().init_gizmo_group::<Among>().add_systems(Startup, set).add_systems(Update, draw.after(Panels));
    }
}

fn set(mut kept: ResMut<GizmoConfigStore>) {
    let (over, _) = kept.config_mut::<Over>();
    (over.line.width, over.depth_bias, over.line.joints) = (3.5, -1.0, GizmoLineJoint::Round(4));
    let (among, _) = kept.config_mut::<Among>();
    (among.line.width, among.depth_bias, among.line.joints) = (3.0, -0.003, GizmoLineJoint::Round(4));
}

fn draw(scan: Res<Scan>, desk: Res<Desk>, hand: Res<Hand>, mut over: Gizmos<Over>, mut among: Gizmos<Among>) {
    let (t, view) = (&scan.told, desk.rig.view());
    let (amber, laser) = (Ink::Amber.of(scan.dark), Ink::Laser.of(scan.dark));
    // with the phone one stands on the way
    if view != View::Phone {
        for w in t.state.path.windows(2).filter(|w| w[0].distance(w[1]) < GAP) {
            among.line(w[0], w[1], amber.with_alpha(if t.state.done { 0.55 } else { 0.8 }));
        }
    }
    let sure = t.now.as_ref().is_none_or(|(n, at)| n.sure && at.elapsed() < STALE);
    if let Some((at, axes)) = scan.phone() {
        let colour = if sure { amber } else { Ink::Wrong.of(scan.dark) };
        if view == View::Phone {
            // the rim of its picture, in its own view
            let (shot, (x, y)) = (desk.rig.shot(), desk.rig.frame(&scan.scene(1.0, 0.0)));
            let corner = |a: f32, b: f32| shot.eye + shot.turn * Vec3::new(a * x, b * y, -1.0);
            over.linestrip([corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0), corner(-1.0, -1.0)], colour.with_alpha(0.55));
        } else {
            let of = |x: f32, y: f32, z: f32| at + axes * Vec3::new(x, y, z);
            let cone = CONE * scan.scale();
            let (a, b) = t.state.lens.map_or((0.67, 0.5), |l| (0.5 * l.width / l.fx, 0.5 * l.height / l.fy));
            let round = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)];
            over.linestrip(round.map(|(x, y)| of(x * PHONE.x, y * PHONE.y, 0.0)), colour);
            over.linestrip(round.map(|(x, y)| of(x * a * cone, y * b * cone, cone)), colour.with_alpha(0.7));
            for (x, y) in &round[..4] {
                over.line(at, of(x * a * cone, y * b * cone, cone), colour.with_alpha(0.7));
            }
        }
    }
    if let Some((now, _)) = t.now.as_ref().filter(|(n, at)| n.sure && at.elapsed() < STALE && !t.state.done) {
        for w in now.line.windows(2).filter(|w| w[0].distance(w[1]) < JUMP) {
            over.line(w[0], w[1], laser);
        }
        if view != View::Phone
            && let (Some((at, _)), Some(a), Some(b)) = (now.pose, now.line.first(), now.line.last())
        {
            over.line(at, *a, laser.with_alpha(0.22));
            over.line(at, *b, laser.with_alpha(0.22));
        }
    }
    if let Some(m) = &desk.measure {
        let eye = desk.rig.shot().eye;
        let cross = |over: &mut Gizmos<Over>, p: Vec3, a: f32| {
            let r = 0.012 * eye.distance(p);
            for v in [Vec3::X, Vec3::Y, Vec3::Z] {
                over.line(p - r * v, p + r * v, amber.with_alpha(a));
            }
        };
        for p in m {
            cross(&mut over, *p, 1.0);
        }
        if let Some(p) = hand.over {
            cross(&mut over, p, 0.7);
        }
        if let Some((a, b)) = desk.measured(&hand) {
            over.line(a, b, amber);
        }
    }
}
