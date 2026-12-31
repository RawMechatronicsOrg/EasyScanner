use std::time::Duration;

use super::*;
use crate::feed::{Card, Now, State, Worker};
use crate::room::Size;

fn told() -> Told {
    let state = State { version: Some(5), used: Some(900), walked_m: Some(12.34), t: Some(130.0), since: Some(10.0), behind_ms: Some(420.0), camera: Some(bevy::math::Vec3::ONE), card: Some(Card { all: 16000.0, free: 9000.0, own: 3300.0 }), workers: vec![Worker { name: "This PC".into(), state: "ready".into(), a_second: 14.25, ..Worker::default() }], ..State::default() };
    let now = Now { n: 5, sure: true, pose: None, unsure_mm: Some(1.26), line: Vec::new(), apart: false };
    Told { link: Link::There, state, now: Some((now, Instant::now())), dots: 2_345_678, area: 58.4, size: Some(Size { length: 4.12, width: 3.04, height: 2.47, ..Size::default() }), here_ms: Some(1130.0), ..Told::default() }
}

fn row(t: &Told, name: &str) -> (String, bool) {
    small(t, &Own::default()).into_iter().find(|r| r.0 == name).map(|r| (r.1, r.2)).unwrap_or_else(|| panic!("no {name}"))
}

fn long_ago(s: f32) -> Instant {
    Instant::now().checked_sub(Duration::from_secs_f32(s)).unwrap()
}

#[test]
fn the_numbers_are_those_that_were_told() {
    let t = told();
    assert_eq!(large(&t).map(|l| l.1), ["4.1 × 3.0 × 2.5 m", "58 m²", "2.35 million"]);
    assert_eq!(row(&t, "walk"), ("2:00".into(), false));
    assert_eq!(row(&t, "walked").0, "12.3 m");
    assert_eq!(row(&t, "from the camera to the room").0, "0.4 s");
    assert_eq!(row(&t, "from the camera to here").0, "1.1 s");
    assert_eq!(row(&t, "the phone's place, sure to"), ("1.3 mm".into(), false));
    assert_eq!(row(&t, "free on that card"), ("9.0 GB of 16.0 GB".into(), false));
    assert_eq!(row(&t, "This PC").0, "14.2 pictures/s");
    assert_eq!(thousands(1234567), "1,234,567");
    assert_eq!(say_of(&t), Say::default(), "nothing is amiss");
}

#[test]
fn what_is_not_told_is_a_dash_and_no_guess() {
    let t = Told { link: Link::There, ..Told::default() };
    assert_eq!(large(&t).map(|l| l.1), ["–", "–", "0"]);
    assert_eq!(row(&t, "walked").0, "–");
    assert_eq!(row(&t, "into the room").0, "–");
    assert!(!small(&t, &Own::default()).iter().any(|r| r.0 == "free on that card"));
}

#[test]
fn what_this_window_does_not_draw_is_said() {
    let rows = |refused| small(&told(), &Own { refused, ..Own::default() }).into_iter().filter(|r| r.0.contains("not drawn")).map(|r| (r.1, r.2)).collect::<Vec<_>>();
    assert!(rows(0).is_empty() && rows(1200) == [("1,200 pieces".to_string(), true)]);
}

#[test]
fn the_pace_is_that_of_the_last_seconds() {
    let mut t = told();
    t.paces = vec![(long_ago(4.0), 100), (long_ago(2.0), 128), (Instant::now(), 156)];
    assert!((pace(&t).unwrap() - 14.0).abs() < 0.1);
    t.paces.truncate(1);
    assert_eq!(pace(&t), None);
}

#[test]
fn a_problem_is_said_and_only_the_one_that_matters() {
    let title = |t: &Told| say_of(t).title;
    let mut t = told();
    t.lost_since = Some(long_ago(0.3));
    assert_eq!(title(&t), "", "a frame or two without a pose is nothing");
    t.lost_since = Some(long_ago(1.0));
    assert_eq!(title(&t), "Lost, go back a little");
    t.state.no_board = true;
    assert_eq!(title(&t), "Lost. Hold still a moment");
    t.now.as_mut().unwrap().1 = long_ago(3.0);
    assert_eq!((title(&t).as_str(), say_of(&t).tone), ("No picture from the phone", Tone::Wrong));
    t.link = Link::Gone;
    assert_eq!(title(&t), "The scan does not answer");
    t.link = Link::NoRoom;
    assert_eq!((title(&t).as_str(), say_of(&t).tone), ("The walk is over", Tone::Calm), "whoever answers has gone on to something else");
    t.state.done = true;
    for link in [Link::Gone, Link::NoRoom, Link::Waiting] {
        t.link = link;
        assert_eq!(title(&t), "", "a finished room needs nobody");
    }
    t.link = Link::Gone;

    t.state.done = false;
    t.thing = true;
    assert_eq!((title(&t).as_str(), say_of(&t).tone), ("The scan is over", Tone::Calm), "the stream of a thing ends with its scan");

    let mut t = told();
    t.state.camera = None;
    t.lost_since = Some(long_ago(20.0));
    assert_eq!(title(&t), "Waking the graphics cards");
    t.state.grid = Some(crate::made::grid(0.01));
    assert_eq!(title(&t), "Learning the place", "nobody is lost before the walk has begun");
    let mut t = told();
    t.state.apart = true;
    assert_eq!(title(&t), "Found again, but not where");
    let mut t = told();
    t.state.card.as_mut().unwrap().free = 200.0;
    assert_eq!(title(&t), "The graphics card is full");
    t.state.finishing = Some(0.42);
    assert_eq!((title(&t).as_str(), say_of(&t).more.as_str()), ("Straightening the room", "42%"));
    let mut t = told();
    t.state.full = 3;
    assert_eq!(title(&t), "", "it was full for a moment, and is not now");
    t.state.broken = true;
    assert_eq!(title(&t), "The room broke off");
    assert_eq!(title(&Told::default()), "Waiting for the scan");
}

#[test]
fn a_finished_room_tells_no_pace_and_no_pose() {
    let mut t = told();
    (t.state.done, t.state.off_mm) = (true, Some(9.2));
    let names: Vec<String> = small(&t, &Own::default()).into_iter().map(|r| r.0).collect();
    assert!(!names.iter().any(|n| n.contains("phone") || n.contains("camera") || n == "into the room"), "{names:?}");
    assert_eq!(row(&t, "off the laser, half of it within").0, "9 mm");
}
