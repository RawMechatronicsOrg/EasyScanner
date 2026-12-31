use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;

use super::*;
use crate::made;
use serde_json::json;

/// What was handed over to be drawn.
#[derive(Default)]
struct Drawn {
    pieces: Mutex<BTreeMap<u64, usize>>,
    seldom: Mutex<std::collections::BTreeSet<u64>>,
    puts: AtomicU64,
    clears: AtomicU64,
}

impl Draws for Drawn {
    fn put(&self, number: u64, _: Vec3, _: f32, dots: &[Dot], seldom: bool) {
        if seldom {
            held(&self.seldom).insert(number);
        } else {
            held(&self.seldom).remove(&number);
        }
        self.puts.fetch_add(1, Ordering::Relaxed);
        held(&self.pieces).insert(number, dots.len());
    }
    fn clear(&self) {
        self.clears.fetch_add(1, Ordering::Relaxed);
        held(&self.pieces).clear();
    }
}

type Says = Arc<Mutex<Box<dyn FnMut(&str) -> (u16, Vec<u8>) + Send>>>;

/// A feed that is none: `says` answers what is asked for. It goes with what is given back.
struct Fed {
    port: u16,
    over: Arc<AtomicBool>,
}

impl Fed {
    fn new(port: u16, says: Says) -> Fed {
        let l = TcpListener::bind(("127.0.0.1", port)).unwrap();
        let (port, over) = (l.local_addr().unwrap().port(), Arc::<AtomicBool>::default());
        let o = over.clone();
        thread::spawn(move || {
            for c in l.incoming() {
                if o.load(Ordering::Relaxed) {
                    return;
                }
                let (mut c, says, o) = (c.unwrap(), says.clone(), o.clone());
                c.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
                thread::spawn(move || {
                    let mut r = BufReader::new(c.try_clone().unwrap());
                    let mut line = String::new();
                    while !o.load(Ordering::Relaxed) {
                        match r.read_line(&mut line) {
                            Ok(0) => return,
                            Ok(_) => {}
                            Err(_) => continue,
                        }
                        let path = line.split(' ').nth(1).unwrap_or_default().to_string();
                        while !line.trim().is_empty() {
                            line.clear();
                            let _ = r.read_line(&mut line);
                        }
                        line.clear();
                        let (status, body) = (held(&says))(&path);
                        let head = format!("HTTP/1.1 {status} so\r\nContent-Length: {}\r\n\r\n", body.len());
                        if o.load(Ordering::Relaxed) || c.write_all(&[head.as_bytes(), &body].concat()).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        Fed { port, over }
    }
}

impl Drop for Fed {
    fn drop(&mut self) {
        self.over.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
    }
}

fn until(what: &str, mut holds: impl FnMut() -> bool) {
    let t = Instant::now();
    while !holds() {
        assert!(t.elapsed() < Duration::from_secs(12), "never: {what}");
        thread::sleep(Duration::from_millis(10));
    }
}

/// The room that is made up, in two halves: version 1 has the first, 2 all of it. `have` gets what it lacks.
fn halves(path: &str, version: i64, more: serde_json::Value) -> (u16, Vec<u8>) {
    let grid = made::grid(0.02);
    let (path, asked) = path.split_once('?').unwrap_or((path, ""));
    let have: i64 = asked.split_once('=').and_then(|(_, n)| n.parse().ok()).unwrap_or(0);
    match path {
        "/room/state" => (200, made::state(&grid, version, more)),
        "/room/cloud" => {
            let all = made::room(&grid, 0.0);
            let half = all.len() / 2;
            let of = |i: usize| if i < half { 1 } else { 2 };
            let next = version.min(have + 1); // an answer at a time, as of a large room
            let part = all.into_iter().enumerate().filter(|(i, _)| of(*i) > have && of(*i) <= next).map(|(_, p)| p).collect();
            (200, made::cloud(next, &part))
        }
        "/room/now" if have < 40 => (200, format!(r#"{{"n": {}, "sure": true, "pose": [[1,0,0,1],[0,1,0,2],[0,0,1,3]], "unsure_mm": 2.0}}"#, have + 1).into_bytes()),
        "/room/now" => (200, Vec::new()),
        _ => (404, Vec::new()),
    }
}

#[test]
fn a_room_grows_as_it_is_told_and_what_is_known_goes_with_it() {
    let version = Arc::new(Mutex::new(1));
    let v = version.clone();
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| halves(p, *held(&v), json!({}))))));
    let drawn = Arc::<Drawn>::default();
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, drawn.clone()).unwrap();
    until("the first half", || f.told().dots > 0);
    let first = f.told().dots;
    *held(&version) = 2;
    let all: usize = made::room(&made::grid(0.02), 0.0).values().map(Vec::len).sum();
    until("all of it", || f.told().dots == all);
    assert!(first < all && held(&drawn.pieces).values().sum::<usize>() == all && drawn.clears.load(Ordering::Relaxed) == 0);
    let t = f.told();
    assert!((t.size.unwrap().length - 4.0).abs() < 0.03 && (t.area - 59.0).abs() < 1.0 && t.link == Link::There);
    assert!(t.here_ms.is_some_and(|m| (900.0..3000.0).contains(&m)), "{:?}", t.here_ms);
    until("the newest frame", || f.told().now.is_some_and(|(n, _)| n.n == 40));
    // nothing is taken twice
    let puts = drawn.puts.load(Ordering::Relaxed);
    thread::sleep(Duration::from_millis(900));
    assert_eq!(drawn.puts.load(Ordering::Relaxed), puts);
}

#[test]
fn what_was_seen_little_is_told_to_who_draws_and_forgotten_again() {
    let all: Vec<i32> = made::room(&made::grid(0.02), 0.0).keys().copied().collect();
    let seldom = Arc::new(Mutex::new(all[..4].to_vec()));
    let (s, tells) = (seldom.clone(), Arc::new(AtomicBool::new(true)));
    let t = tells.clone();
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| halves(p, 2, if t.load(Ordering::Relaxed) { json!({"seldom": *held(&s)}) } else { json!({}) })))));
    let drawn = Arc::<Drawn>::default();
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, drawn.clone()).unwrap();
    let are = |n: &[i32]| held(&drawn.seldom).iter().copied().eq(n.iter().map(|n| *n as u64));
    until("four are marked", || are(&all[..4]) && f.told().seldom > 0.0);
    *held(&seldom) = all[2..3].to_vec();
    until("one is left", || are(&all[2..3]));
    seldom.lock().unwrap().clear();
    until("none is", || are(&[]) && f.told().seldom == 0.0);
    // and where it is not said any more, as of a room finished with --steady end
    *held(&seldom) = all[..4].to_vec();
    until("four are again", || are(&all[..4]));
    tells.store(false, Ordering::Relaxed);
    until("nobody says it", || are(&[]) && f.told().seldom == 0.0 && f.told().state.seldom.is_none());
}

#[test]
fn when_the_feed_goes_away_the_room_stays_and_when_it_is_back_it_goes_on() {
    let drawn = Arc::<Drawn>::default();
    let says = |version: i64| -> Says { Arc::new(Mutex::new(Box::new(move |p: &str| halves(p, version, json!({}))))) };
    let feed = Fed::new(0, says(1));
    let port = feed.port;
    let f = Follow::live(&format!("http://127.0.0.1:{port}/room"), None, drawn.clone()).unwrap();
    until("the first half", || f.told().dots > 0);
    let first = f.told().dots;
    drop(feed);
    until("it is said to be gone", || f.told().link == Link::Gone);
    assert_eq!(f.told().dots, first, "what was there stays");
    let _feed = Fed::new(port, says(2));
    until("it goes on", || f.told().dots > first && f.told().link == Link::There);
    assert_eq!(drawn.clears.load(Ordering::Relaxed), 0, "and did not begin anew");
}

#[test]
fn another_room_takes_the_place_of_the_one_before() {
    let which = Arc::new(Mutex::new("one"));
    let w = which.clone();
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| {
        let out = *held(&w);
        halves(p, if out == "one" { 2 } else { 1 }, json!({"out": out}))
    }))));
    let drawn = Arc::<Drawn>::default();
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, drawn.clone()).unwrap();
    let all: usize = made::room(&made::grid(0.02), 0.0).values().map(Vec::len).sum();
    until("the first room", || f.told().dots == all);
    until("its frames", || f.told().now.is_some_and(|(n, _)| n.n == 40));
    *held(&which) = "two";
    until("the second", || f.told().state.out.as_deref() == Some("two") && f.told().dots > 0);
    assert!(f.told().dots < all && held(&drawn.pieces).values().sum::<usize>() == f.told().dots);
    until("its frames, from the first on", || f.told().now.is_some());
}

#[test]
fn an_older_builder_without_the_newest_frame_and_one_that_has_no_room() {
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(|p: &str| if p.starts_with("/room/now") { (404, Vec::new()) } else { halves(p, 2, json!({})) }))));
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, Arc::<Drawn>::default()).unwrap();
    until("the room", || f.told().dots > 0);
    assert!(f.told().now.is_none() && f.told().state.camera.is_some() && f.told().link == Link::There);
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(|_: &str| (404, Vec::new())))));
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, Arc::<Drawn>::default()).unwrap();
    until("nobody has one", || f.told().link == Link::NoRoom);
}

#[test]
fn a_scan_of_a_thing_is_shown_where_there_is_no_room() {
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(|p: &str| {
        let dots: Vec<f32> = (0..4000).flat_map(|i| [100.0 + (i % 80) as f32, 50.0 + (i / 80) as f32, -((i % 7) as f32) * 5.0, (i % 4) as f32]).collect();
        match p {
            "/cloud?have=0" => (200, [format!("{{\"cloud\": 3, \"dots\": {}}}\n", dots.len() / 4).as_bytes(), bytemuck::cast_slice(&dots)].concat()),
            _ if p.starts_with("/frame") => {
                let mut h = [0.0f32; 78];
                (h[2], h[4], h[5], h[6], h[72]) = (1.0, 120.0, 60.0, -300.0, 0.4);
                (200, [&b"{\"ts_ns\": 9, \"w\": 2, \"h\": 2, \"header\": 78, \"floats\": 78}\n"[..], bytemuck::cast_slice(&h), &[0; 6]].concat())
            }
            _ => (if p.starts_with("/state") { 404 } else { 204 }, Vec::new()),
        }
    }))));
    let at = format!("http://127.0.0.1:{}", feed.port);
    let drawn = Arc::<Drawn>::default();
    let f = Follow::live(&at, Some(&at), drawn.clone()).unwrap();
    until("the thing", || f.told().dots == 4000);
    let t = f.told();
    let s = t.size.unwrap();
    assert!(t.thing && (s.length - 0.079).abs() < 0.002 && (s.width - 0.049).abs() < 0.002 && (s.height - 0.030).abs() < 0.002, "{s:?}");
    assert!(held(&drawn.pieces)[&0] == 4000);
    until("the phone over it", || f.told().now.is_some());
    let (at, axes) = f.told().now.unwrap().0.pose.unwrap();
    // that there is no room is no news of the thing
    thread::sleep(SILENT + Duration::from_millis(700));
    assert_eq!(f.told().link, Link::There);
    assert!(at.distance(Vec3::new(0.12, -0.06, 0.3)) < 1e-5 && axes.z_axis.distance(Vec3::NEG_Z) < 1e-6, "{at} {axes}");
}

#[test]
fn a_finished_room_is_opened_from_its_folder() {
    let d = std::env::temp_dir().join(format!("easyscanner-viewer-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let grid = made::grid(0.02);
    assert!(Follow::folder(&d, &Drawn::default()).err().unwrap().contains("room.json"));
    // what builders before this feed left lacks much of it
    std::fs::write(d.join("room.json"), made::state(&grid, 7, json!({"size_mm": [4000, 3000, 2500], "lens": null, "card": null, "judged": {"median_mm": 8.0}}))).unwrap();
    std::fs::write(d.join("room.bin"), made::cloud(7, &made::room(&grid, 0.4))).unwrap();
    let drawn = Drawn::default();
    let f = Follow::folder(&d, &drawn).unwrap();
    let t = f.told();
    assert!(t.link == Link::Folder && t.state.done && t.dots == held(&drawn.pieces).values().sum::<usize>() && (t.size.unwrap().width - 3.0).abs() < 0.03);
    assert!(f.hit(Vec3::ZERO, Vec3::NEG_Z, 0.02, 9.0).is_some_and(|p| (p.z + 1.25).abs() < 0.01));
    std::fs::write(d.join("room.bin"), &made::cloud(7, &made::room(&grid, 0.4))[..999]).unwrap();
    assert!(Follow::folder(&d, &drawn).err().unwrap().contains("breaks off"));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_feed_elsewhere_than_on_this_pc_is_not_asked() {
    for no in ["http://192.0.2.1:8770/room", "https://127.0.0.1", "127.0.0.1:8770"] {
        assert!(Follow::live(no, None, Arc::<Drawn>::default()).is_err(), "{no}");
    }
}

/// Where the guide answers and its builder does not: the room's name alone, and nothing for the others (scantool.py: `Built.state`, `answer`).
fn no_builder(path: &str, more: serde_json::Value) -> (u16, Vec<u8>) {
    let mut s = json!({"out": "made-up"});
    s.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    (200, if path.starts_with("/room/state") { s.to_string().into_bytes() } else { Vec::new() })
}

#[test]
fn a_builder_that_does_not_answer_takes_nothing_from_the_room() {
    // 0: it answers; 1: it does not; 2: the guide knows that it has ended
    let how = Arc::new(AtomicU64::new(0));
    let h = how.clone();
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| match h.load(Ordering::Relaxed) {
        0 => halves(p, 2, json!({})),
        1 => no_builder(p, json!({})),
        _ => no_builder(p, json!({"broken": "it has ended"})),
    }))));
    let drawn = Arc::<Drawn>::default();
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, drawn.clone()).unwrap();
    let all: usize = made::room(&made::grid(0.02), 0.0).values().map(Vec::len).sum();
    until("the room", || f.told().dots == all);
    let title = || crate::words::say_of(&f.told()).title;
    // for a moment: nothing of it is seen, and nothing is taken once more
    let puts = drawn.puts.load(Ordering::Relaxed);
    how.store(1, Ordering::Relaxed);
    thread::sleep(Duration::from_millis(1200));
    assert!(f.told().link == Link::There && f.told().dots == all && f.told().state.points.is_some());
    how.store(0, Ordering::Relaxed);
    thread::sleep(Duration::from_millis(1200));
    assert_eq!((drawn.clears.load(Ordering::Relaxed), drawn.puts.load(Ordering::Relaxed)), (0, puts));
    // for longer: it is said
    how.store(1, Ordering::Relaxed);
    until("that nobody answers is said", || title() == "The scan does not answer");
    how.store(2, Ordering::Relaxed);
    until("that it has ended is said", || title() == "The room broke off");
    assert_eq!((f.told().dots, drawn.clears.load(Ordering::Relaxed)), (all, 0), "and the room stays");
    how.store(0, Ordering::Relaxed);
    until("it goes on", || !title().contains("broke") && f.told().link == Link::There);
}

/// A host that streams from `begun` on; of a scan of a thing, with a preview of so many points.
fn host(path: &str, begun: Instant, dots: usize) -> (u16, Vec<u8>) {
    if path.starts_with("/frame") {
        let mut h = [0.0f32; 78];
        (h[2], h[4], h[5], h[6], h[72]) = (1.0, 120.0, 60.0, -300.0, 0.4);
        let head = format!("{{\"ts_ns\": {}, \"w\": 2, \"h\": 2, \"header\": 78, \"floats\": 78}}\n", 1 + begun.elapsed().as_nanos());
        return (200, [head.as_bytes(), bytemuck::cast_slice(&h), &[0; 6]].concat());
    }
    let p: Vec<f32> = (0..dots).flat_map(|i| [100.0 + (i % 80) as f32, 50.0 + (i / 80) as f32, 0.0, 1.0]).collect();
    if path == "/cloud?have=0" && dots > 0 { (200, [format!("{{\"cloud\": 3, \"dots\": {dots}}}\n").as_bytes(), bytemuck::cast_slice(&p)].concat()) } else { (204, Vec::new()) }
}

#[test]
fn while_the_cards_wake_the_phone_is_not_said_to_be_silent() {
    let begun = Instant::now();
    let phone = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| host(p, begun, 0)))));
    // nobody has a room; then the guide knows of one; then its builder answers, and waits for its cards
    let guide = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| match begun.elapsed().as_secs_f32() {
        s if s < 1.0 => (404, Vec::new()),
        s if s < 2.5 => no_builder(p, json!({})),
        _ if p.starts_with("/room/state") => (200, made::state(&made::grid(0.02), 0, json!({"camera": null, "ahead": null, "path": null, "used": 0, "since": null, "workers": [{"name": "a", "state": "starting"}]}))),
        _ => (200, Vec::new()),
    }))));
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", guide.port), Some(&format!("http://127.0.0.1:{}", phone.port)), Arc::<Drawn>::default()).unwrap();
    until("the host's frames", || f.told().now.is_some());
    until("the builder", || f.told().state.grid.is_some());
    while begun.elapsed() < Duration::from_millis(7000) {
        let (t, s) = (f.told(), crate::words::say_of(&f.told()));
        assert!(!t.thing && s.title == "Waking the graphics cards", "{s:?}");
        thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn a_thing_after_a_room_and_a_room_after_a_thing() {
    for done in [true, false] {
        let (table, begun) = (Arc::<AtomicBool>::default(), Instant::now());
        let (a, b) = (table.clone(), table.clone());
        // at the table the guide has no room any more, and the host streams a scan; while the room was walked it streamed too, and had no preview
        let phone = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| host(p, begun, if a.load(Ordering::Relaxed) { 4000 } else { 0 })))));
        let guide = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| if b.load(Ordering::Relaxed) { (404, Vec::new()) } else { halves(p, 2, if done { json!({"size_mm": [4000, 3000, 2500]}) } else { json!({}) }) }))));
        let drawn = Arc::<Drawn>::default();
        let f = Follow::live(&format!("http://127.0.0.1:{}/room", guide.port), Some(&format!("http://127.0.0.1:{}", phone.port)), drawn.clone()).unwrap();
        let all: usize = made::room(&made::grid(0.02), 0.0).values().map(Vec::len).sum();
        let title = || crate::words::say_of(&f.told()).title;
        until("the room", || f.told().dots == all && !f.told().thing);
        table.store(true, Ordering::Relaxed);
        until("the thing", || f.told().thing && f.told().dots == 4000);
        let t = f.told();
        assert!(title().is_empty() && !t.state.done && t.state.path.is_empty() && held(&drawn.pieces).values().sum::<usize>() == 4000, "nothing of the room is left: {}", title());
        table.store(false, Ordering::Relaxed);
        until("the room again", || f.told().dots == all && !f.told().thing);
        thread::sleep(Duration::from_millis(1500));
        assert!(f.told().dots == all && title().is_empty() && held(&drawn.pieces).values().sum::<usize>() == all, "{}", title());
    }
}

#[test]
fn a_room_whose_feed_is_gone_stays_though_the_host_streams_on() {
    let begun = Instant::now();
    let phone = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| host(p, begun, 0)))));
    let guide = Fed::new(0, Arc::new(Mutex::new(Box::new(|p: &str| halves(p, 2, json!({}))))));
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", guide.port), Some(&format!("http://127.0.0.1:{}", phone.port)), Arc::<Drawn>::default()).unwrap();
    let dots: usize = made::room(&made::grid(0.02), 0.0).values().map(Vec::len).sum();
    until("the room", || f.told().dots == dots && f.told().link == Link::There);
    drop(guide);
    until("it is said", || crate::words::say_of(&f.told()).title == "The scan does not answer");
    thread::sleep(Duration::from_secs(2));
    assert!(f.told().dots == dots && !f.told().thing && f.told().link == Link::Gone);
}

/// Draws, but falls over at each of its first so many pieces.
struct Falls(Drawn, AtomicU64);

impl Draws for Falls {
    fn put(&self, number: u64, low: Vec3, span: f32, dots: &[Dot], seldom: bool) {
        if self.1.load(Ordering::Relaxed) > 0 {
            self.1.fetch_sub(1, Ordering::Relaxed);
            panic!("this is a test: a thread falls over");
        }
        self.0.put(number, low, span, dots, seldom);
    }
    fn clear(&self) {
        self.0.clear();
    }
}

#[test]
fn a_thread_that_falls_over_says_so_and_begins_anew() {
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(|p: &str| halves(p, 2, json!({}))))));
    let draws = Arc::new(Falls(Drawn::default(), AtomicU64::new(2)));
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, draws.clone()).unwrap();
    let title = || crate::words::say_of(&f.told()).title;
    until("it is said", || title() == "This window has lost the thread");
    let all: usize = made::room(&made::grid(0.02), 0.0).values().map(Vec::len).sum();
    until("all of it is drawn", || held(&draws.0.pieces).values().sum::<usize>() == all && f.told().dots == all);
    until("and nothing more is said", || title().is_empty());
    assert_eq!(draws.0.clears.load(Ordering::Relaxed), 0, "what was on the screen stayed there meanwhile");
}

#[test]
fn a_feed_that_is_newer_than_this_program_is_not_guessed_at() {
    let newer = Arc::new(AtomicBool::new(false));
    let n = newer.clone();
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| halves(p, 2, json!({"feed": if n.load(Ordering::Relaxed) { feed::KNOWN + 1 } else { feed::KNOWN }}))))));
    let drawn = Arc::<Drawn>::default();
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, drawn.clone()).unwrap();
    until("the room", || f.told().dots > 0 && f.told().link == Link::There);
    newer.store(true, Ordering::Relaxed);
    until("it is said", || crate::words::say_of(&f.told()).title == "This window is older than the scan");
    assert!(f.told().dots > 0, "what was there stays");
    let d = std::env::temp_dir().join(format!("easyscanner-newer-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("room.json"), made::state(&made::grid(0.02), 7, json!({"feed": feed::KNOWN + 1}))).unwrap();
    assert!(Follow::folder(&d, &Drawn::default()).err().unwrap().contains("newer"));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_thing_that_grows_is_never_taken_from_the_screen() {
    let (asked, begun) = (AtomicU64::new(0), Instant::now());
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| {
        if !p.starts_with("/cloud") {
            return if p.starts_with("/state") { (404, Vec::new()) } else { host(p, begun, 0) };
        }
        // each time it reaches 15 cm further, and so lies in other bounds; at last there is nothing of it
        let n = asked.fetch_add(1, Ordering::Relaxed) + 1;
        let far = if n < 20 { 150.0 * n as f32 } else { 0.0 };
        let dots: Vec<f32> = (0..if n < 20 { 900 } else { 0 }).flat_map(|i| [far * i as f32 / 900.0, -far * (i % 7) as f32 / 7.0, 0.0, 1.0]).collect();
        (200, [format!("{{\"cloud\": {n}, \"dots\": {}}}\n", dots.len() / 4).as_bytes(), bytemuck::cast_slice(&dots)].concat())
    }))));
    let at = format!("http://127.0.0.1:{}", feed.port);
    let drawn = Arc::<Drawn>::default();
    let f = Follow::live(&at, Some(&at), drawn.clone()).unwrap();
    until("it is large", || f.told().size.is_some_and(|s| s.length > 2.0));
    assert!(drawn.puts.load(Ordering::Relaxed) > 8 && drawn.clears.load(Ordering::Relaxed) == 0 && held(&drawn.pieces)[&0] == 900);
    until("nothing is left of it", || held(&drawn.pieces)[&0] == 0 && f.told().dots == 0);
    assert_eq!(drawn.clears.load(Ordering::Relaxed), 0);
}

#[test]
fn no_feed_can_make_the_screen_flash() {
    // each answer is of another room, or has another grid, and all of it is there at once
    for grid in [false, true] {
        let n = AtomicU64::new(0);
        let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| {
            if !p.starts_with("/room/state") {
                return halves(p, 1, json!({}));
            }
            let i = n.fetch_add(1, Ordering::Relaxed);
            let g = made::grid(if grid && i % 2 == 1 { 0.03 } else { 0.02 });
            (200, made::state(&g, 1, if grid { json!({}) } else { json!({"out": format!("room {i}")}) }))
        }))));
        let drawn = Arc::<Drawn>::default();
        let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, drawn.clone()).unwrap();
        until("something is drawn", || drawn.puts.load(Ordering::Relaxed) > 0);
        thread::sleep(Duration::from_secs(5));
        let clears = drawn.clears.load(Ordering::Relaxed);
        assert!((1..=3).contains(&clears), "{clears} times in 5 s");
        drop(f);
    }
}

#[test]
fn what_the_card_has_lost_is_handed_over_once_more() {
    let all = made::room(&made::grid(0.02), 0.0);
    let seldom: Vec<i32> = all.keys().copied().take(3).collect();
    let s = seldom.clone();
    let feed = Fed::new(0, Arc::new(Mutex::new(Box::new(move |p: &str| halves(p, 2, json!({"seldom": s}))))));
    let (before, after) = (Arc::<Drawn>::default(), Arc::<Drawn>::default());
    let f = Follow::live(&format!("http://127.0.0.1:{}/room", feed.port), None, before.clone()).unwrap();
    until("the room", || held(&before.pieces).len() == all.len() && held(&before.seldom).len() == 3);
    f.hand_over_again(after.clone());
    until("all of it again", || held(&after.pieces).len() == all.len());
    assert!(*held(&after.pieces) == *held(&before.pieces) && *held(&after.seldom) == *held(&before.seldom) && after.clears.load(Ordering::Relaxed) == 0);
}
