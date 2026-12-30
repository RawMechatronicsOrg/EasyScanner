//! Pictures of the window without a window, for whoever works on it: `--stills FILE.json --out FOLDER`, and a film of it, raw, to the standard output.
//!
//! FILE.json: `[{"at": 12.0, "view": "behind", "colour": "height", "numbers": true, "ceiling": false, "file": "a.png"}, ...]`: seconds after it began, what is set then,
//! and where the picture goes. Without `file` it is only set. The last one ends it.

use std::io::Write;
use std::path::PathBuf;

use bevy::camera::RenderTarget;
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk};
use serde_json::Value;

use crate::panel::Does;
use crate::rig::View;
use crate::window::{Desk, Paint};

pub struct Stills {
    pub size: [u32; 2],
    pub steps: Vec<Value>,
    pub out: PathBuf,
    /// So many pictures a second go to the standard output, RGB, one after another; 0: none.
    pub film: f32,
}

pub fn view(name: &str) -> Option<View> {
    Some(match name {
        "phone" => View::Phone,
        "behind" => View::Behind,
        "free" => View::Free,
        "above" => View::Above,
        _ => return None,
    })
}

pub fn paint(name: &str) -> Option<Paint> {
    Some(match name {
        "picture" => Paint::Picture,
        "height" => Paint::Height,
        "newest" => Paint::Age,
        "card" => Paint::Card,
        "seldom" => Paint::Seldom,
        _ => return None,
    })
}

#[derive(Resource)]
struct Shoot {
    stills: Stills,
    next: usize,
    target: Handle<Image>,
    /// Pictures of the film that were asked for, and that came.
    asked: u64,
    /// After the last one: how long till it is written.
    left: Option<f32>,
}

pub struct StillsPlugin(pub Stills);

impl Plugin for StillsPlugin {
    fn build(&self, app: &mut App) {
        let [w, h] = self.0.size;
        let target = app.world_mut().resource_mut::<Assets<Image>>().add(Image::new_target_texture(w, h, TextureFormat::Rgba8UnormSrgb, None));
        let stills = Stills { size: self.0.size, steps: self.0.steps.clone(), out: self.0.out.clone(), film: self.0.film };
        app.insert_resource(Shoot { stills, next: 0, target, asked: 0, left: None }).add_systems(PreUpdate, aim).add_systems(Last, shoot);
    }
}

/// The camera looks into the picture; there is no window.
fn aim(mut commands: Commands, shoot: Res<Shoot>, eyes: Query<Entity, Added<Camera3d>>) {
    for e in &eyes {
        commands.entity(e).insert(RenderTarget::Image(shoot.target.clone().into()));
    }
}

fn shoot(mut commands: Commands, mut shoot: ResMut<Shoot>, time: Res<Time<Real>>, mut desk: ResMut<Desk>, mut exit: MessageWriter<AppExit>) {
    let now = time.elapsed_secs();
    if let Some(left) = &mut shoot.left {
        *left -= time.delta_secs();
        if *left < 0.0 {
            exit.write(AppExit::Success);
        }
        return;
    }
    if shoot.stills.film > 0.0 && now * shoot.stills.film >= shoot.asked as f32 {
        shoot.asked += 1;
        commands.spawn(Screenshot::image(shoot.target.clone())).observe(|got: On<ScreenshotCaptured>| {
            if let Some(b) = &got.image.data {
                let rgb: Vec<u8> = b.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
                let _ = std::io::stdout().lock().write_all(&rgb);
            }
        });
    }
    let Some(step) = shoot.stills.steps.get(shoot.next).cloned() else {
        shoot.left = Some(1.0);
        return;
    };
    if f64::from(now) < step["at"].as_f64().unwrap_or(0.0) {
        return;
    }
    shoot.next += 1;
    if let Some(v) = step["view"].as_str().and_then(view) {
        desk.does(Does::Look(v));
    }
    if let Some(p) = step["colour"].as_str().and_then(paint) {
        desk.paint = p;
    }
    if let Some(n) = step["numbers"].as_bool() {
        desk.numbers = n;
    }
    if let Some(n) = step["ceiling"].as_bool() {
        desk.no_ceiling = !n;
    }
    if let Some(m) = step["measure"].as_array() {
        let at = |v: &Value| Some(Vec3::new(v[0].as_f64()? as f32, v[1].as_f64()? as f32, v[2].as_f64()? as f32));
        desk.measure = Some(m.iter().filter_map(at).collect());
    }
    if let Some(f) = step["file"].as_str() {
        let path = shoot.stills.out.join(f);
        commands.spawn(Screenshot::image(shoot.target.clone())).observe(save_to_disk(path));
    }
}
