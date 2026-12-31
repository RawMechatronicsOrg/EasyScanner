//! What stands over the picture: what is amiss, large and at the top; three numbers and the buttons at the bottom; all other numbers at the side, on demand.
//! The colours are those of the guide's page, and as there the screen gives little light while a room is walked: the flash has to outshine it.

use bevy::prelude::*;
use bevy::text::{FontSize, FontSource};

use crate::rig::View;
use crate::words::{self, Say, Tone};
use crate::window::{Desk, Hand, Paint, Scan};

const FONT: [&[u8]; 2] = [include_bytes!("../../android/app/src/main/res/font/geist_regular.ttf"), include_bytes!("../../android/app/src/main/res/font/geist_semibold.ttf")];
/// Rows of small numbers there can be.
const ROWS: usize = 26;

/// What a colour is for.
#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ink {
    Text,
    Soft,
    Quiet,
    Amber,
    Laser,
    Wrong,
}

impl Ink {
    /// `dark`: the room is, and the screen is to give as little light as can still be read from two metres away.
    pub fn of(self, dark: bool) -> Color {
        let [r, g, b] = match (self, dark) {
            (Ink::Text, false) => [250, 250, 250],
            (Ink::Soft, false) => [183, 183, 183],
            (Ink::Quiet, false) => [143, 143, 143],
            (Ink::Amber, false) => [255, 167, 70],
            (Ink::Laser, false) => [53, 211, 154],
            (Ink::Wrong, _) => [240, 80, 60],
            (Ink::Text, true) => [226, 182, 132],
            (Ink::Soft, true) => [169, 131, 87],
            (Ink::Quiet, true) => [153, 118, 72],
            (Ink::Amber, true) => [217, 131, 36],
            (Ink::Laser, true) => [43, 181, 133],
        };
        Color::srgb_u8(r, g, b)
    }
}

/// The sheet under words that stand on the picture.
fn sheet(dark: bool) -> Color {
    if dark { Color::srgba(0.0, 0.0, 0.0, 0.86) } else { Color::srgba(0.03, 0.03, 0.03, 0.86) }
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    Large(usize),
    Name(usize),
    Value(usize),
    Title,
    More,
    Hint,
    Tag,
}

#[derive(Component)]
struct Sheet;
/// The strip at the bottom: the picture has its middle above it.
#[derive(Component)]
pub struct Strip;
#[derive(Component)]
struct Buttons;
#[derive(Component)]
struct Row(usize);
#[derive(Component)]
struct Side;
#[derive(Component)]
struct Banner;
#[derive(Component)]
struct Rim;
#[derive(Component)]
struct TagBox;
#[derive(Component)]
struct HintBox;

/// What a button does.
#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
pub enum Does {
    Look(View),
    Paint(Paint),
    Ceiling,
    Measure,
    Numbers,
}

pub const KEYS: [(Does, KeyCode, &str, &str); 12] = [
    (Does::Look(View::Phone), KeyCode::Digit1, "1", "With the phone"),
    (Does::Look(View::Behind), KeyCode::Digit2, "2", "Behind it"),
    (Does::Look(View::Free), KeyCode::Digit3, "3", "Free"),
    (Does::Look(View::Above), KeyCode::Digit4, "4", "From above"),
    (Does::Paint(Paint::Picture), KeyCode::Digit5, "5", "Picture"),
    (Does::Paint(Paint::Height), KeyCode::Digit6, "6", "Height"),
    (Does::Paint(Paint::Age), KeyCode::Digit7, "7", "Newest"),
    (Does::Paint(Paint::Card), KeyCode::Digit8, "8", "By card"),
    (Does::Paint(Paint::Seldom), KeyCode::Digit9, "9", "Seen little"),
    (Does::Ceiling, KeyCode::KeyC, "C", "No ceiling"),
    (Does::Measure, KeyCode::KeyM, "M", "Measure"),
    (Does::Numbers, KeyCode::KeyN, "N", "Numbers"),
];

/// The plain font at this size, for whoever writes on the picture too.
pub fn plain(fonts: &mut Assets<Font>, size: f32) -> TextFont {
    TextFont { font: FontSource::Handle(fonts.add(Font::from_bytes(FONT[0].to_vec()))), font_size: FontSize::Px(size), ..default() }
}

pub struct PanelPlugin;

impl Plugin for PanelPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PostStartup, lay_out).add_systems(Update, (press, fold, say, count, dress, light, tag).chain().in_set(Panels));
    }
}

#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Panels;

fn lay_out(mut commands: Commands, mut fonts: ResMut<Assets<Font>>, eye: Single<Entity, With<Camera3d>>) {
    let [plain, bold] = FONT.map(|f| fonts.add(Font::from_bytes(f.to_vec())));
    let font = |bold_: bool, size: f32| TextFont { font: FontSource::Handle(if bold_ { bold.clone() } else { plain.clone() }), font_size: FontSize::Px(size), ..default() };
    let word = |ink: Ink, bold: bool, size: f32| (Text::default(), font(bold, size), TextColor(ink.of(false)), ink);
    let row = |gap: f32| Node { display: Display::Flex, align_items: AlignItems::Center, column_gap: px(gap), row_gap: px(8), flex_wrap: FlexWrap::Wrap, ..default() };
    commands.spawn((Node { width: percent(100), height: percent(100), flex_direction: FlexDirection::Column, justify_content: JustifyContent::SpaceBetween, ..default() }, UiTargetCamera(*eye))).with_children(|all| {
        // what is to be said, across the top
        all.spawn((Node { display: Display::None, flex_direction: FlexDirection::Column, padding: UiRect::axes(px(26), px(14)), row_gap: px(4), ..default() }, BackgroundColor(sheet(false)), Sheet, Banner)).with_children(|b| {
            b.spawn((word(Ink::Text, true, 54.0), Slot::Title));
            b.spawn((word(Ink::Soft, false, 24.0), Slot::More));
        });
        // over the strip: what the hand is to do, at the left; the small numbers, at the right
        all.spawn(Node { flex_grow: 1.0, min_height: px(0), align_items: AlignItems::FlexEnd, padding: UiRect::all(px(16)), ..default() }).with_children(|b| {
            b.spawn((Node { display: Display::None, padding: UiRect::axes(px(12), px(6)), border_radius: BorderRadius::all(px(4)), ..default() }, BackgroundColor(sheet(false)), Sheet, HintBox)).with_children(|b| {
                b.spawn((word(Ink::Amber, false, 22.0), Slot::Hint));
            });
            b.spawn((Node { display: Display::None, flex_direction: FlexDirection::Column, padding: UiRect::axes(px(18), px(12)), row_gap: px(3), margin: UiRect::left(Val::Auto), width: px(440), max_height: percent(100), overflow: Overflow::clip(), border_radius: BorderRadius::all(px(6)), ..default() }, BackgroundColor(sheet(false)), Sheet, Side)).with_children(|b| {
                for i in 0..ROWS {
                    b.spawn((Node { display: Display::None, justify_content: JustifyContent::SpaceBetween, column_gap: px(16), ..default() }, Row(i))).with_children(|r| {
                        r.spawn((word(Ink::Soft, false, 16.0), TextLayout::no_wrap(), Slot::Name(i)));
                        r.spawn((word(Ink::Text, true, 16.0), TextLayout::no_wrap(), Slot::Value(i)));
                    });
                }
            });
        });
        // the strip: three numbers, and what can be done
        all.spawn((Node { padding: UiRect::axes(px(26), px(12)), justify_content: JustifyContent::SpaceBetween, row_gap: px(10), column_gap: px(28), ..default() }, BackgroundColor(sheet(false)), Sheet, Strip)).with_children(|b| {
            b.spawn(Node { column_gap: px(34), ..default() }).with_children(|b| {
                for (i, (name, _)) in words::large(&default()).into_iter().enumerate() {
                    b.spawn(Node { flex_direction: FlexDirection::Column, ..default() }).with_children(|b| {
                        b.spawn((word(Ink::Text, true, 34.0), TextLayout::no_wrap(), Slot::Large(i)));
                        b.spawn((Text::new(name), font(false, 15.0), TextColor(Ink::Soft.of(false)), Ink::Soft, TextLayout::no_wrap()));
                    });
                }
            });
            b.spawn((row(12.0), Buttons)).with_children(|b| {
                for group in [0..4, 4..9, 9..12] {
                    b.spawn((Node { border: UiRect::all(px(1)), border_radius: BorderRadius::all(px(6)), overflow: Overflow::clip(), ..default() }, BorderColor::all(Ink::Quiet.of(false)))).with_children(|b| {
                        for (does, _, key, name) in &KEYS[group] {
                            b.spawn((Button, *does, Node { padding: UiRect::axes(px(12), px(9)), column_gap: px(7), align_items: AlignItems::Baseline, ..default() }, BackgroundColor(Color::NONE))).with_children(|b| {
                                b.spawn((Text::new(*key), font(false, 12.0), TextColor(Ink::Quiet.of(false)), Ink::Quiet));
                                b.spawn((Text::new(*name), font(false, 16.0), TextColor(Ink::Soft.of(false)), TextLayout::no_wrap(), Ink::Soft));
                            });
                        }
                    });
                }
            });
        });
        // round all of it, where something is amiss
        all.spawn((Node { display: Display::None, position_type: PositionType::Absolute, width: percent(100), height: percent(100), border: UiRect::all(px(6)), ..default() }, BorderColor::all(Ink::Wrong.of(false)), Rim));
        // beside what is measured
        all.spawn((Node { display: Display::None, position_type: PositionType::Absolute, padding: UiRect::axes(px(10), px(3)), border_radius: BorderRadius::all(px(4)), ..default() }, BackgroundColor(sheet(false)), Sheet, TagBox)).with_children(|b| {
            b.spawn((word(Ink::Amber, true, 26.0), TextLayout::no_wrap(), Slot::Tag));
        });
    });
}

/// A button, or its key.
fn press(buttons: Query<(&Interaction, &Does), Changed<Interaction>>, keys: Option<Res<ButtonInput<KeyCode>>>, mut desk: ResMut<Desk>) {
    for (_, does) in buttons.iter().filter(|(i, _)| **i == Interaction::Pressed) {
        desk.does(*does);
    }
    if let Some(keys) = keys {
        for (does, key, _, _) in KEYS {
            if keys.just_pressed(key) {
                desk.does(does);
            }
        }
    }
}

/// The buttons beside the numbers where there is room, else under them.
fn fold(strip: Single<(&mut Node, &ComputedNode), With<Strip>>, mut buttons: Single<&mut Node, (With<Buttons>, Without<Strip>)>, scale: Res<UiScale>) {
    let (mut node, laid) = strip.into_inner();
    let wide = laid.size.x * laid.inverse_scale_factor / scale.0;
    let (to, items) = if wide > 2050.0 { (FlexDirection::Row, AlignItems::Center) } else { (FlexDirection::Column, AlignItems::Stretch) };
    if node.flex_direction != to {
        (node.flex_direction, node.align_items) = (to, items);
        (buttons.flex_wrap, buttons.flex_shrink) = if to == FlexDirection::Row { (FlexWrap::NoWrap, 0.0) } else { (FlexWrap::Wrap, 1.0) };
    }
}

fn put(text: &mut Mut<Text>, to: &str) {
    if text.0 != to {
        text.0 = to.to_string();
    }
}

fn show(node: &mut Mut<Node>, on: bool) {
    let to = if on { Display::Flex } else { Display::None };
    if node.display != to {
        node.display = to;
    }
}

fn say(scan: Res<Scan>, desk: Res<Desk>, mut words: Query<(&Slot, &mut Text, &mut Ink, &mut TextFont)>, mut banner: Single<&mut Node, (With<Banner>, Without<Rim>, Without<HintBox>)>, rim: Single<(&mut Node, &mut BorderColor), (With<Rim>, Without<HintBox>)>, mut hint: Single<&mut Node, With<HintBox>>) {
    let Say { tone, title, more } = words::say_of(&scan.told);
    show(&mut banner, !title.is_empty());
    let (mut node, mut edge) = rim.into_inner();
    show(&mut node, tone != Tone::Calm);
    let ink = match tone {
        Tone::Calm => Ink::Soft,
        Tone::Now => Ink::Amber,
        Tone::Wrong => Ink::Wrong,
    };
    let colour = BorderColor::all(ink.of(scan.dark));
    if *edge != colour {
        *edge = colour;
    }
    let untold = desk.paint == Paint::Seldom && scan.told.state.seldom.is_none() && scan.told.dots > 0;
    let to_do = desk.hint().or(untold.then_some("This scan does not tell what was seen little"));
    show(&mut hint, to_do.is_some());
    for (slot, mut text, mut own, mut font) in &mut words {
        match slot {
            Slot::Title => {
                put(&mut text, &title);
                own.set_if_neq(ink);
                // what is no trouble need not be read from across the room
                let size = FontSize::Px(if tone == Tone::Calm { 34.0 } else { 58.0 });
                if font.font_size != size {
                    font.font_size = size;
                }
            }
            Slot::More => put(&mut text, &more),
            Slot::Hint => put(&mut text, to_do.unwrap_or_default()),
            _ => {}
        }
    }
}

/// The numbers, three times a second: faster nobody reads them.
fn count(scan: Res<Scan>, desk: Res<Desk>, time: Res<Time<Real>>, mut next: Local<f32>, mut words: Query<(&Slot, &mut Text, &mut Ink)>, mut rows: Query<(&Row, &mut Node)>, mut side: Single<&mut Node, (With<Side>, Without<Row>)>) {
    show(&mut side, desk.numbers);
    if time.elapsed_secs() < *next && !desk.is_changed() {
        return;
    }
    *next = time.elapsed_secs() + 0.33;
    let (large, small) = (words::large(&scan.told), if desk.numbers { words::small(&scan.told, &scan.own) } else { Vec::new() });
    for (slot, mut text, mut ink) in &mut words {
        match *slot {
            Slot::Large(i) => put(&mut text, &large[i].1),
            Slot::Name(i) => put(&mut text, small.get(i).map_or("", |r| &r.0)),
            Slot::Value(i) => {
                put(&mut text, small.get(i).map_or("", |r| &r.1));
                ink.set_if_neq(if small.get(i).is_some_and(|r| r.2) { Ink::Wrong } else { Ink::Text });
            }
            _ => {}
        }
    }
    for (row, mut node) in &mut rows {
        show(&mut node, row.0 < small.len());
    }
}

/// The buttons: which is on, and which the mouse is over.
fn dress(desk: Res<Desk>, scan: Res<Scan>, buttons: Query<(&Does, &Interaction, &mut BackgroundColor, &Children)>, mut inks: Query<&mut Ink>) {
    for (does, over, mut back, words) in buttons {
        let on = desk.is_on(*does);
        let grey = |a: f32| if scan.dark { Color::srgba(0.32, 0.22, 0.1, a) } else { Color::srgba(0.35, 0.35, 0.35, a) };
        let to = if on { grey(0.75) } else if *over != Interaction::None { grey(0.35) } else { Color::NONE };
        back.set_if_neq(BackgroundColor(to));
        if let Some(mut ink) = words.get(1).and_then(|w| inks.get_mut(*w).ok()) {
            ink.set_if_neq(if on { Ink::Text } else { Ink::Soft });
        }
    }
}

/// Every word in the colour of its kind, for a room that is dark or not.
fn light(scan: Res<Scan>, mut words: Query<(Ref<Ink>, &mut TextColor)>, mut sheets: Query<&mut BackgroundColor, With<Sheet>>, mut was: Local<Option<bool>>) {
    let anew = was.replace(scan.dark) != Some(scan.dark);
    for (ink, mut colour) in &mut words {
        if anew || ink.is_changed() {
            colour.0 = ink.of(scan.dark);
        }
    }
    if anew {
        for mut s in &mut sheets {
            s.0 = sheet(scan.dark);
        }
    }
}

/// The length that is measured, beside its middle.
fn tag(hand: Res<Hand>, desk: Res<Desk>, eye: Single<(&Camera, &GlobalTransform)>, scale: Res<UiScale>, mut words: Query<(&Slot, &mut Text)>, mut node: Single<&mut Node, With<TagBox>>) {
    let at = desk.measured(&hand).and_then(|(a, b)| Some((eye.0.world_to_viewport(eye.1, (a + b) / 2.0).ok()?, a.distance(b))));
    show(&mut node, at.is_some());
    let Some((at, far)) = at else { return };
    (node.left, node.top) = (px(at.x / scale.0 + 14.0), px(at.y / scale.0 - 18.0));
    for (_, mut text) in words.iter_mut().filter(|(s, _)| **s == Slot::Tag) {
        put(&mut text, &if far < 9.9995 { format!("{:.0} mm", far * 1000.0) } else { format!("{far:.2} m") });
    }
}
