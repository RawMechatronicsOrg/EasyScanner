//! What other programs want to see in the room beside the cloud: lines and words, asked from each of them some times a second (docs/LIVE_FEED.md, "A layer of your own").

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bevy::prelude::*;
use serde_json::Value;

use crate::feed::json;
use crate::http::Get;
use crate::inside::Over;
use crate::panel::{Panels, plain};
use crate::window::Scan;

/// So many words of all layers are shown, and so many places of a line are taken.
const WORDS: usize = 64;
const PLACES: usize = 20_000;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layer {
    pub lines: Vec<(Color, Vec<Vec3>)>,
    pub words: Vec<(Color, Vec3, String)>,
}

fn colour(v: &Value) -> Color {
    let of = |s: &str| {
        let n = u32::from_str_radix(s.strip_prefix('#').filter(|s| s.len() == 6)?, 16).ok()?;
        Some(Color::srgb_u8((n >> 16) as u8, (n >> 8) as u8, n as u8))
    };
    v.as_str().and_then(of).unwrap_or(Color::srgb_u8(110, 190, 255))
}

fn place(v: &Value) -> Option<Vec3> {
    let n = |i: usize| v[i].as_f64().map(|x| x as f32).filter(|x| x.is_finite());
    Some(Vec3::new(n(0)?, n(1)?, n(2)?))
}

impl Layer {
    /// What is not as it should be is left out, the rest is shown.
    pub fn read(b: &[u8]) -> Option<Layer> {
        let v = json(b).filter(Value::is_object)?;
        let list = |k: &str| v[k].as_array().cloned().unwrap_or_default();
        let (mut left, mut lines) = (PLACES, Vec::new());
        for l in list("lines") {
            let mut p: Vec<Vec3> = l["points"].as_array().into_iter().flatten().filter_map(place).take(left).collect();
            left -= p.len();
            if l["closed"].as_bool() == Some(true) && p.len() > 2 {
                p.push(p[0]);
            }
            lines.push((colour(&l["colour"]), p));
        }
        let words = list("words").iter().filter_map(|w| Some((colour(&w["colour"]), place(&w["at"])?, w["text"].as_str()?.chars().take(60).collect()))).take(WORDS).collect();
        Some(Layer { lines, words })
    }
}

/// The layers, each kept new by a thread. What nobody answers for is not shown.
#[derive(Resource, Clone, Default)]
pub struct Layers(Vec<Arc<Mutex<Layer>>>, Arc<AtomicBool>);

impl Layers {
    /// Each an address on this PC, or a file.
    pub fn follow(of: &[String]) -> std::io::Result<Layers> {
        let mut out = Layers::default();
        for a in of {
            let kept = Arc::<Mutex<Layer>>::default();
            let mut get = if a.starts_with("http") { Some(Get::new(a)?) } else { None };
            let (to, file, over) = (kept.clone(), a.clone(), out.1.clone());
            std::thread::Builder::new().name("layer".into()).spawn(move || {
                while !over.load(Ordering::Relaxed) {
                    let b = match &mut get {
                        Some(g) => g.get("").ok().filter(|(s, _)| *s == 200).map(|(_, b)| b),
                        None => std::fs::read(&file).ok(),
                    };
                    *to.lock().unwrap_or_else(PoisonError::into_inner) = b.and_then(|b| Layer::read(&b)).unwrap_or_default();
                    std::thread::sleep(Duration::from_millis(400));
                }
            })?;
            out.0.push(kept);
        }
        Ok(out)
    }

    pub fn now(&self) -> Vec<Layer> {
        self.0.iter().map(|l| l.lock().unwrap_or_else(PoisonError::into_inner).clone()).collect()
    }
}

pub struct LayersPlugin(pub Layers);

#[derive(Component)]
struct Word(usize);

impl Plugin for LayersPlugin {
    fn build(&self, app: &mut App) {
        if !self.0.0.is_empty() {
            app.insert_resource(self.0.clone()).add_systems(PostStartup, begin).add_systems(Update, show.after(Panels));
        }
    }
}

fn begin(mut commands: Commands, mut fonts: ResMut<Assets<Font>>, eye: Single<Entity, With<Camera3d>>) {
    let font = plain(&mut fonts, 17.0);
    for i in 0..WORDS {
        commands.spawn((Node { display: Display::None, position_type: PositionType::Absolute, padding: UiRect::axes(px(7), px(2)), border_radius: BorderRadius::all(px(4)), ..default() }, BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.75)), GlobalZIndex(-1), UiTargetCamera(*eye), Word(i))).with_child((Text::default(), font.clone(), TextLayout::no_wrap()));
    }
}

fn show(layers: Res<Layers>, scan: Res<Scan>, scale: Res<UiScale>, eye: Single<(&Camera, &GlobalTransform)>, mut over: Gizmos<Over>, mut nodes: Query<(&Word, &mut Node, &Children)>, mut texts: Query<(&mut Text, &mut TextColor)>) {
    let all = layers.now();
    // no brighter than the rest while the room is dark
    let dim = |c: Color| if scan.dark { Color::from(c.to_linear() * 0.6) } else { c };
    for (c, p) in all.iter().flat_map(|l| &l.lines) {
        over.linestrip(p.iter().copied(), dim(*c));
    }
    let words: Vec<_> = all.iter().flat_map(|l| &l.words).take(WORDS).collect();
    for (word, mut node, children) in &mut nodes {
        let at = words.get(word.0).and_then(|w| Some((*w, eye.0.world_to_viewport(eye.1, w.1).ok()?)));
        let to = if at.is_some() { Display::Flex } else { Display::None };
        if node.display != to {
            node.display = to;
        }
        let Some(((c, _, text), at)) = at else { continue };
        (node.left, node.top) = (px(at.x / scale.0 + 6.0), px(at.y / scale.0 - 12.0));
        if let Some((mut t, mut ink)) = children.first().and_then(|c| texts.get_mut(*c).ok()) {
            if t.0 != *text {
                t.0.clone_from(text);
            }
            ink.set_if_neq(TextColor(dim(*c)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_odd_in_a_layer_is_left_out_and_the_rest_is_there() {
        let l = Layer::read(br##"{"lines": [{"colour": "#ff0080", "closed": true, "points": [[0, 0, 0], [1, 0, 0], ["x", 0, 0], [1, 1, 0]]}, {"points": [[1, 2]]}, 5], "words": [{"at": [1, 2, 3], "text": "a table"}, {"text": "nowhere"}], "more": 1}"##).unwrap();
        assert_eq!(l.lines[0], (Color::srgb_u8(255, 0, 128), vec![Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::ZERO]));
        assert!(l.lines[1].1.is_empty() && l.lines.len() == 3 && l.words.len() == 1 && l.words[0].2 == "a table");
        assert!(Layer::read(b"nothing").is_none() && Layer::read(b"{}") == Some(Layer::default()));
        let many = format!(r#"{{"lines": [{{"points": [{}]}}, {{"points": [[1,2,3]]}}]}}"#, vec!["[0,0,0]"; 30_000].join(","));
        assert_eq!(Layer::read(many.as_bytes()).unwrap().lines.iter().map(|l| l.1.len()).sum::<usize>(), PLACES);
    }

    #[test]
    fn a_layer_from_a_file_is_new_when_the_file_is() {
        let f = std::env::temp_dir().join(format!("easyscanner-layer-{}.json", std::process::id()));
        let l = Layers::follow(&[f.to_string_lossy().into_owned()]).unwrap();
        let until = |n: usize| {
            let t = std::time::Instant::now();
            while l.now()[0].words.len() != n {
                assert!(t.elapsed() < Duration::from_secs(8));
                std::thread::sleep(Duration::from_millis(20));
            }
        };
        until(0);
        std::fs::write(&f, br#"{"words": [{"at": [0, 0, 0], "text": "here"}]}"#).unwrap();
        until(1);
        std::fs::remove_file(&f).unwrap();
        until(0);
        assert!(Layers::follow(&["http://192.0.2.1/x".into()]).is_err());
    }
}
