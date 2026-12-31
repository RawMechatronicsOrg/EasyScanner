//! What a running `easyscanner-host live` or `replay` sees, for a program on
//! this PC: the newest frame with what the engine found in it, and the cloud
//! (docs/REMOTE.md). On a port of 127.0.0.1.
//!
//! `GET /frame?after=<ts_ns>`, with `&full=1` at the picture's own size, and
//! `GET /cloud?have=<n>`: as [`View::newest`] and [`View::newest_cloud`] give
//! them, `204` when there is nothing newer. The other way, for the phone's
//! screen: `POST /cloud`, dots in place of the engine's preview
//! ([`View::give_cloud`]); `POST /room`, the pieces of a room to lie over its
//! picture, and `POST /mend`, where the tracker's way lies in that room
//! ([`View::give_room`], [`View::give_mend`]). And for who draws that room as
//! the phone would see it: `GET /eye?after=<ts_ns>`, where the phone is
//! ([`Film::eye`]), and `POST /picture`, one picture of the film for its
//! screen ([`Film::give`]).

use std::net::{Ipv4Addr, TcpListener};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use easyscanner_engine::h;
use easyscanner_stream::film::Film;
use easyscanner_stream::message::{Cloud, Dot, Message, Picture, Pose, Room, ty};
use easyscanner_stream::room::{Shelf, Way};
use serde_json::{Value, json};

use crate::decode::halved;
use crate::http::{Answer, Request, Server};
use crate::yuv::{Colour, Range};

/// The newest there is. Nothing is kept until somebody has asked once.
#[derive(Default)]
pub struct View {
    asked: AtomicBool,
    now: Mutex<Now>,
    given: Mutex<Given>,
    film: Film,
}

/// What a program of this PC gave for the phone's screen.
#[derive(Default)]
struct Given {
    /// A cloud was given: the engine's own preview does not go to the phone any more.
    clouds: bool,
    /// The newest, until it has gone.
    cloud: Option<Vec<Dot>>,
    room: Shelf,
    mend: Option<Mend>,
    way: Way,
    /// The part of the walk that `way` is of.
    part: Option<i64>,
    /// The phone draws the room over its picture: it says so in its `STATUS`.
    drawn: bool,
}

/// Where the tracker's way lies in the room, by who builds that.
#[derive(Clone, Debug, PartialEq)]
struct Mend {
    room: u32,
    mended: u32,
    /// On a walk with no board: the part of the walk it is of.
    part: Option<i64>,
    /// What takes a point of the room, m, z up, to where the tracker has it, m. `None`: nobody knows yet where this part lies.
    by: Option<[[f64; 4]; 3]>,
    size: [u32; 2],
    lens: [f32; 4],
    bend: [f32; 5],
}

#[derive(Default)]
struct Now {
    ts_ns: i64,
    w: usize,
    h: usize,
    /// YUV 4:2:0, its planes one after the other, and whether 0–255 or 16–235.
    planes: Vec<u8>,
    full_range: bool,
    /// The engine's result: its header and what it draws, in the frame's own pixels.
    floats: Vec<f32>,
    /// On a walk with no board: which part of it the pose is in, and where the parts are ([`crate::boardless::Boardless::part`]).
    part: Option<Value>,
    /// Counts the clouds.
    cloud: u64,
    /// x, y, z (mm) and level of each dot.
    dots: Vec<f32>,
}

impl View {
    /// Whether anybody looks.
    pub fn asked(&self) -> bool {
        self.asked.load(Ordering::Relaxed)
    }

    fn now(&self) -> MutexGuard<'_, Now> {
        self.now.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A frame of `size`, its planes in `colour`, and its result; `part`: the part of a walk with no board its pose is in.
    pub fn frame(&self, ts_ns: i64, size: (usize, usize), planes: Vec<u8>, colour: Colour, floats: &[f32], part: Option<Value>) {
        let mut v = self.now();
        v.part = part;
        (v.ts_ns, v.w, v.h, v.planes, v.full_range) = (ts_ns, size.0, size.1, planes, colour.range == Range::Full);
        v.floats.clear();
        v.floats.extend_from_slice(floats);
    }

    pub fn cloud(&self, dots: Vec<f32>) {
        let mut v = self.now();
        v.cloud += 1;
        v.dots = dots;
    }

    fn given(&self) -> MutexGuard<'_, Given> {
        self.given.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Dots for the phone's small view, which turns what a `CLOUD` brings: `body` has x, y, z (mm, z up) and level of each as
    /// floats, as [`View::newest_cloud`] gives them, and at most as many as a `CLOUD` has.
    pub fn give_cloud(&self, body: &[u8]) -> Result<(), String> {
        let (dots, rest) = body.as_chunks::<16>();
        if !rest.is_empty() || dots.len() > Cloud::MOST {
            return Err(format!("{} bytes: at most {} dots of four floats", body.len(), Cloud::MOST));
        }
        let dots: Vec<Dot> = dots
            .iter()
            .map(|d| [0, 4, 8, 12].map(|i| f32::from_le_bytes(d[i..i + 4].try_into().unwrap())))
            .map(|[x, y, z, level]| Dot { p: [x, y, z], level: level.clamp(0.0, 3.0) as u8 })
            .collect();
        if dots.iter().any(|d| d.p.iter().any(|v| !v.is_finite())) {
            return Err("a dot that is nowhere".into());
        }
        let mut g = self.given();
        (g.clouds, g.cloud) = (true, Some(dots));
        Ok(())
    }

    /// Whether a program gives the phone's clouds.
    pub fn gives_clouds(&self) -> bool {
        self.given().clouds
    }

    /// The newest that was given, once.
    pub fn take_cloud(&self) -> Option<Vec<Dot>> {
        self.given().cloud.take()
    }

    /// Pieces of a room, the payload of a `ROOM` message (docs/STREAM.md): kept, and sent to the phone while it draws them.
    pub fn give_room(&self, body: &[u8]) -> Result<(), String> {
        match Message::decode(ty::ROOM, body) {
            Ok(Some(Message::Room(r))) => self.given().room.put(r),
            Ok(_) => Err("not a ROOM".into()),
            Err(e) => Err(e.to_string()),
        }
    }

    /// Where the tracker's way lies in the room now: `{"room": n, "mended": n, "part": n or null, "by": three rows of four or null, "lens": {width, height, fx,
    /// fy, cx, cy, dist}}`.
    pub fn give_mend(&self, body: &[u8]) -> Result<(), String> {
        let v: Value = serde_json::from_slice(body).map_err(|e| e.to_string())?;
        let number = |v: &Value| v.as_f64().filter(|n| n.is_finite());
        let whole = |k: &str| v[k].as_u64().and_then(|n| u32::try_from(n).ok()).ok_or(format!("{k} is no number of a u32"));
        let lens = &v["lens"];
        let of_lens = |k: &str| number(&lens[k]).ok_or(format!("lens.{k} is no number"));
        let bend: Vec<f32> = lens["dist"].as_array().map(|a| a.iter().filter_map(number).map(|n| n as f32).collect()).unwrap_or_default();
        let by = match &v["by"] {
            Value::Null => None,
            by => {
                let rows: Vec<Vec<f64>> = by.as_array().map(|a| a.iter().map(|r| r.as_array().map(|r| r.iter().filter_map(number).collect()).unwrap_or_default()).collect()).unwrap_or_default();
                let mut m = [[0.0; 4]; 3];
                if rows.len() != 3 || rows.iter().any(|r| r.len() != 4) {
                    return Err("by is not three rows of four numbers".into());
                }
                for (a, b) in m.iter_mut().zip(&rows) {
                    a.copy_from_slice(b);
                }
                Some(m)
            }
        };
        let (width, height) = (of_lens("width")?, of_lens("height")?);
        if !(1.0..=16384.0).contains(&width) || !(1.0..=16384.0).contains(&height) {
            return Err("a lens of no size".into());
        }
        let mend = Mend {
            room: whole("room")?,
            mended: whole("mended")?,
            part: v["part"].as_i64(),
            by,
            size: [width as u32, height as u32],
            lens: [of_lens("fx")? as f32, of_lens("fy")? as f32, of_lens("cx")? as f32, of_lens("cy")? as f32],
            bend: bend.try_into().map_err(|_| "lens.dist is not five numbers")?,
        };
        self.given().mend = Some(mend);
        Ok(())
    }

    /// Whether a program builds a room of what the phone sees, and has said where its way lies in it.
    pub fn has_room(&self) -> bool {
        self.given().mend.is_some()
    }

    /// What the phone says of the room over its picture, its `STATUS`'s `layer`: an object while it draws it. Nothing of it goes up the way to a phone that does not.
    pub fn draws_room(&self, layer: &Value) {
        self.given().drawn = !layer.is_null();
        self.film.told(layer);
    }

    /// Another connection, whose pictures go over `to`: whoever is there has nothing of the room.
    pub fn phone_is_new(&self, to: impl Fn(Picture) -> bool + Send + Sync + 'static) {
        self.film.begin(to);
        let mut g = self.given();
        g.drawn = false;
        g.room.begin();
    }

    /// Where the frame at `ts_ns` was taken from in the room, for a phone that draws it: `head`, the result's header; `part`, as [`crate::boardless::Boardless::part`] tells;
    /// `gyro`, the gyroscope's axes and delay. `None`: there is no room, or nobody draws it.
    pub fn pose(&self, ts_ns: i64, head: &[f32], part: Option<i64>, gyro: Option<([f32; 4], f32)>) -> Option<Pose> {
        let p = self.pose_of(ts_ns, head, part, gyro)?;
        self.film.pose(p);
        Some(p)
    }

    fn pose_of(&self, ts_ns: i64, head: &[f32], part: Option<i64>, gyro: Option<([f32; 4], f32)>) -> Option<Pose> {
        let mut g = self.given();
        if !g.drawn {
            return None;
        }
        let m = g.mend.clone()?;
        let mut p = Pose { ts_ns, room: m.room, mended: m.mended, size: m.size, lens: m.lens, bend: m.bend, unsure_mm: head[h::POSE_SIGMA_MM], ..Pose::default() };
        if let Some((q, ms)) = gyro {
            (p.flags, p.gyro, p.gyro_ms) = (Pose::GYRO, q, ms);
        }
        let told = &head[h::CAM_X..=h::YAW];
        if head[h::POSE_FROM_MARKERS] != 1.0 || told.iter().any(|v| !v.is_finite()) {
            g.way.forget();
            return Some(p);
        }
        // a part that has only just begun: who builds the room has not said a word of it yet
        let Some(by) = m.by.filter(|_| m.part == part) else {
            g.way.forget();
            p.flags |= Pose::APART;
            return Some(p);
        };
        if g.part != part {
            g.part = part;
            g.way.forget();
        }
        let (turn, place) = in_room(told, &by);
        let (going, turning) = g.way.step(ts_ns, turn, place);
        p.flags |= Pose::KNOWN;
        (p.turn, p.place, p.going, p.turning) = (turn.map(|v| v as f32), place.map(|v| v as f32), going, turning);
        Some(p)
    }

    /// What of the room goes to a phone that draws it next, no more than `most` bytes; those pieces before others that lie before the camera at `seen`.
    pub fn next_of_room(&self, most: usize, seen: Option<&Pose>) -> Option<Room> {
        let mut g = self.given();
        if !g.drawn {
            return None;
        }
        // a step ahead of the camera is what somebody looks at
        let near = seen.filter(|p| p.flags & Pose::KNOWN != 0).map(|p| {
            let [w, x, y, z] = p.turn;
            let ahead = [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)];
            [0, 1, 2].map(|i| p.place[i] + 1.2 * ahead[i])
        });
        g.room.next(most, near)
    }

    /// For who gives them: whether the phone draws the room, and how much of it is here.
    fn told(&self) -> Value {
        let g = self.given();
        let (pieces, dots, waiting) = g.room.counts();
        json!({"draws": g.drawn, "room": g.room.room(), "pieces": pieces, "dots": dots, "waiting": waiting})
    }

    /// The newest frame, when it is later than `after`: a line of JSON (`ts_ns`, `w`, `h` of the picture given, `full_range`,
    /// `header`, how many of the `floats` are the result's header; on a walk with no board `part` and `laid` too), the floats, and the picture in YUV 4:2:0: at half its size,
    /// or as it is (`full`).
    pub fn newest(&self, after: i64, full: bool) -> Option<Vec<u8>> {
        self.asked.store(true, Ordering::Relaxed);
        let v = self.now();
        if v.ts_ns <= after || v.planes.is_empty() {
            return None;
        }
        let half = (!full).then(|| halved(v.w, v.h, &v.planes));
        let (w, hgt, planes) = half.as_ref().map_or((v.w, v.h, &v.planes), |(w, h, p)| (*w, *h, p));
        let mut line = json!({"ts_ns": v.ts_ns, "w": w, "h": hgt, "full_range": v.full_range, "header": h::LEN, "floats": v.floats.len()});
        if let (Some(l), Some(Value::Object(p))) = (line.as_object_mut(), &v.part) {
            l.extend(p.clone());
        }
        let mut b = format!("{line}\n").into_bytes();
        b.extend(v.floats.iter().flat_map(|f| f.to_le_bytes()));
        b.extend_from_slice(planes);
        Some(b)
    }

    /// The newest preview of the cloud, when it is not number `have`: a line of
    /// JSON (`cloud`, `dots`), then x, y, z (mm, the board's) and level of each dot, as floats.
    pub fn newest_cloud(&self, have: u64) -> Option<Vec<u8>> {
        self.asked.store(true, Ordering::Relaxed);
        let v = self.now();
        if v.cloud == have {
            return None;
        }
        let mut b = format!("{}\n", json!({"cloud": v.cloud, "dots": v.dots.len() / 4})).into_bytes();
        b.extend(v.dots.iter().flat_map(|f| f.to_le_bytes()));
        Some(b)
    }
}

/// A pose of a result's header (the camera's place, mm, and its turn, degrees; `scantool/live.py`, `pose_of`) in the room: camera to room, w, x, y, z, and the place,
/// m. `by`: what takes a point of the room to where the tracker has it.
fn in_room(told: &[f32], by: &[[f64; 4]; 3]) -> ([f64; 4], [f64; 3]) {
    let [x, y, z, r, p, w] = std::array::from_fn(|i| told[i] as f64);
    let (sr, cr) = r.to_radians().sin_cos();
    let (sp, cp) = p.to_radians().sin_cos();
    let (sy, cy) = w.to_radians().sin_cos();
    let axes = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]];
    // x_tracker = B x_room + b, so x_room = Bᵀ (x_tracker - b)
    let off = [x / 1000.0 - by[0][3], y / 1000.0 - by[1][3], z / 1000.0 - by[2][3]];
    let place = [0, 1, 2].map(|i| (0..3).map(|k| by[k][i] * off[k]).sum::<f64>());
    let turn: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| by[k][i] * axes[k][j]).sum()));
    (scan_algo::geom::quat_from_mat(&turn), place)
}

pub fn serve(port: u16, view: Arc<View>) -> Result<Server, String> {
    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map_err(|e| format!("--view {port}: {e}"))?;
    Server::start(l, Arc::new(move |r: &Request| answer(&view, r))).map_err(|e| format!("--view {port}: {e}"))
}

/// A cloud and its number, x, y, z and level of each dot; `None` when it is not another than the one asked with.
pub type Newer = Option<(u64, Vec<[f32; 4]>)>;

/// What two phones see on one port: `/frame?eye=b` b's frames, a's where no eye is named, and `/cloud` the one `joined` has for
/// both, asked with the number a program has. Where that says `None`, nothing joins them, it is the cloud of a's engine.
pub fn serve_two(port: u16, views: [Arc<View>; 2], joined: impl Fn(u64) -> Option<Newer> + Send + Sync + 'static) -> Result<Server, String> {
    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map_err(|e| format!("--view {port}: {e}"))?;
    let both = move |r: &Request| {
        let a = answer(&views[usize::from(r.query("eye") == Some("b"))], r);
        // who may not have a phone's picture may not have the cloud
        if !(r.method == "GET" && r.path == "/cloud" && matches!(a.status, 200 | 204)) {
            return a;
        }
        let have = r.query("have").and_then(|v| v.parse().ok()).unwrap_or(0);
        let Some(newer) = joined(have) else { return a };
        let bytes = newer.map(|(n, dots)| {
            let mut b = format!("{}\n", json!({"cloud": n, "dots": dots.len()})).into_bytes();
            b.extend(dots.iter().flatten().flat_map(|f| f.to_le_bytes()));
            b
        });
        Answer::bytes(if bytes.is_some() { 200 } else { 204 }, "application/octet-stream", bytes.unwrap_or_default())
    };
    Server::start(l, Arc::new(both)).map_err(|e| format!("--view {port}: {e}"))
}

fn answer(view: &View, r: &Request) -> Answer {
    // a page of the web whose name was made to lead here does not get the camera's picture
    if !r.header("host").is_some_and(|h| matches!(h.rsplit_once(':').map_or(h, |(name, _)| name), "127.0.0.1" | "localhost")) {
        return Answer::error(403, "from this PC, by its number");
    }
    if r.method == "POST" {
        // a page of the web can post here without asking, but not without saying where it is from
        if r.header("origin").is_some() {
            return Answer::error(403, "not from a web page");
        }
        let taken = match r.path.as_str() {
            "/cloud" => view.give_cloud(&r.body),
            "/room" => view.give_room(&r.body),
            "/mend" => view.give_mend(&r.body),
            "/picture" => return view.film.give(&r.body).map_or_else(|e| Answer::error(400, &e), |told| Answer::json(200, &told)),
            _ => return Answer::error(404, "POST /cloud, /room, /mend or /picture"),
        };
        return taken.map_or_else(|e| Answer::error(400, &e), |()| Answer::json(200, &view.told()));
    }
    let number = |k: &str| r.query(k).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
    let found = match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/frame") => view.newest(number("after"), number("full") == 1),
        ("GET", "/cloud") => view.newest_cloud(number("have") as u64),
        ("GET", "/eye") => return Answer::json(200, &view.film.eye(number("after"))),
        _ => return Answer::error(404, "GET /frame, /cloud or /eye"),
    };
    found.map_or_else(|| Answer::bytes(204, "application/octet-stream", Vec::new()), |b| Answer::bytes(200, "application/octet-stream", b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_given_once_and_at_the_size_asked_for() {
        let v = View::default();
        assert!(!v.asked() && v.newest(0, true).is_none() && v.asked());
        let (w, h) = (8, 4);
        let planes: Vec<u8> = (0..w * h).map(|i| i as u8).chain([100; 8]).chain([200; 8]).collect();
        v.frame(5, (w, h), planes.clone(), Colour::CAMERA, &[1.0, 2.0], None);
        let split = |b: Vec<u8>| {
            let at = b.iter().position(|c| *c == b'\n').unwrap() + 1;
            (serde_json::from_slice::<serde_json::Value>(&b[..at]).unwrap(), b[at..].to_vec())
        };
        let (j, b) = split(v.newest(4, true).unwrap());
        assert_eq!((&j["w"], &j["h"], &j["ts_ns"], &j["full_range"], &j["floats"]), (&json!(8), &json!(4), &json!(5), &json!(true), &json!(2)));
        assert_eq!((&b[..8], &b[8..]), (&[1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat()[..], &planes[..]));
        let (j, b) = split(v.newest(4, false).unwrap());
        assert_eq!((&j["w"], &j["h"], b.len()), (&json!(4), &json!(2), 8 + 4 * 2 * 3 / 2));
        assert!(v.newest(5, true).is_none() && j.get("part").is_none() && j.get("laid").is_none());
        // on a walk with no board
        v.frame(6, (w, h), planes.clone(), Colour::CAMERA, &[1.0, 2.0], Some(json!({"part": 2, "laid": [{"part": 1, "r": [[1.0]], "t": [5.0]}]})));
        let (j, b) = split(v.newest(5, true).unwrap());
        assert_eq!((&j["part"], &j["laid"][0]["t"], &j["ts_ns"], &b[8..]), (&json!(2), &json!([5.0]), &json!(6), &planes[..]));
        assert!(v.newest_cloud(0).is_none());
        v.cloud(vec![1.0; 8]);
        assert!(v.newest_cloud(0).is_some_and(|b| b.len() > 32) && v.newest_cloud(1).is_none());
    }

    #[test]
    fn two_phones_are_seen_on_one_port_and_the_cloud_is_the_one_that_joins_them() {
        let views = [Arc::<View>::default(), Arc::<View>::default()];
        let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap().local_addr().unwrap().port();
        let joins = Arc::new(AtomicBool::new(true));
        let j = joins.clone();
        let _s = serve_two(port, views.clone(), move |have| j.load(Ordering::SeqCst).then(|| (have != 4).then(|| (4, vec![[1.0, 2.0, 3.0, 0.0]; 2])))).unwrap();
        let mut c = crate::http::Client::new((Ipv4Addr::LOCALHOST, port).into(), format!("127.0.0.1:{port}"));
        let get = |c: &mut crate::http::Client, path: &str| {
            let r = c.request("GET", path, None, std::time::Duration::from_secs(5)).unwrap();
            let head = r.body.split(|b| *b == b'\n').next().map_or(json!(null), |h| serde_json::from_slice(h).unwrap_or(json!(null)));
            (r.status, head, r.body.len())
        };
        assert_eq!((get(&mut c, "/frame").0, get(&mut c, "/frame?eye=b").0), (204, 204));
        for (v, ts) in views.iter().zip([7, 9]) {
            v.frame(ts, (2, 2), vec![5; 6], Colour::CAMERA, &[], None);
            v.cloud(vec![0.0; 4]);
        }
        assert_eq!((&get(&mut c, "/frame").1["ts_ns"], &get(&mut c, "/frame?eye=a").1["ts_ns"], &get(&mut c, "/frame?eye=b&full=1").1["ts_ns"]), (&json!(7), &json!(7), &json!(9)));
        assert_eq!(get(&mut c, "/frame?eye=b&after=9").0, 204);
        let (status, head, len) = get(&mut c, "/cloud?have=1");
        assert_eq!((status, &head["cloud"], &head["dots"], len), (200, &json!(4), &json!(2), head.to_string().len() + 1 + 32));
        assert_eq!(get(&mut c, "/cloud?have=4").0, 204);
        // a cloud that is given to a phone is answered as on a port of its own
        let own = c.request("POST", "/cloud", Some(&[0; 16]), std::time::Duration::from_secs(5)).unwrap();
        assert!(own.status == 200 && serde_json::from_slice::<Value>(&own.body).unwrap()["draws"] == json!(false) && views[0].gives_clouds());
        joins.store(false, Ordering::SeqCst);
        assert_eq!(get(&mut c, "/cloud?have=0").1["cloud"], 1, "a's own where nothing joins them");
    }

    fn ask_of(v: &View, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Answer {
        let headers = headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        answer(v, &Request { method: method.into(), path: path.into(), query: Vec::new(), headers, body: body.to_vec(), arrived: std::time::Instant::now() })
    }

    #[test]
    fn a_cloud_that_is_given_waits_until_it_is_taken() {
        let v = View::default();
        let own = [("host", "127.0.0.1:8192")];
        let dots = |n: usize| -> Vec<u8> { (0..n).flat_map(|i| [i as f32, -2.0, 1500.0, 3.0]).flat_map(f32::to_le_bytes).collect() };
        assert!(!v.gives_clouds() && v.take_cloud().is_none());
        assert_eq!(ask_of(&v, "POST", "/cloud", &own, &dots(5)).status, 200);
        assert_eq!(ask_of(&v, "POST", "/cloud", &own, &dots(2)).status, 200);
        assert_eq!(v.take_cloud(), Some(vec![Dot { p: [0.0, -2.0, 1500.0], level: 3 }, Dot { p: [1.0, -2.0, 1500.0], level: 3 }]), "the newest");
        assert!(v.gives_clouds() && v.take_cloud().is_none());
        // none too many, whole ones, and somewhere; and none of a web page's
        assert_eq!(ask_of(&v, "POST", "/cloud", &own, &dots(Cloud::MOST)).status, 200);
        let nowhere: Vec<u8> = [f32::NAN, 0.0, 0.0, 1.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        for bad in [dots(Cloud::MOST + 1), dots(1)[..15].to_vec(), nowhere] {
            assert_eq!(ask_of(&v, "POST", "/cloud", &own, &bad).status, 400, "{} bytes", bad.len());
        }
        assert_eq!(v.take_cloud().map(|d| d.len()), Some(Cloud::MOST), "what is refused changes nothing");
        assert_eq!(ask_of(&v, "POST", "/cloud", &[("host", "127.0.0.1:8192"), ("origin", "https://example.com")], &dots(1)).status, 403);
        assert_eq!(ask_of(&v, "POST", "/cloud", &[("host", "example.com")], &dots(1)).status, 403);
        assert_eq!(ask_of(&v, "POST", "/frame", &own, &dots(1)).status, 404);
        assert!(v.take_cloud().is_none());
    }

    fn mend(part: Value, by: Value) -> Value {
        json!({"room": 77, "mended": 3, "part": part, "by": by, "lens": {"width": 1440, "height": 1080, "fx": 1100.0, "fy": 1101.0, "cx": 719.5, "cy": 539.5, "dist": [0.1, -0.2, 0.0, 0.0, 0.05]}})
    }

    #[test]
    fn a_pose_is_told_in_the_room_as_its_builder_has_it() {
        let v = View::default();
        let own = [("host", "127.0.0.1:8192")];
        // worked out by scantool's own code: live.pose_of, and build.now for a way that is mended so
        let by = json!([[0.994829448, 0.088922198, 0.04906335, 0.03], [0.087036299, -0.995428653, 0.039325294, -0.02], [0.052335956, -0.034851668, -0.998021197, 0.05]]);
        let mut head = vec![0.0f32; h::LEN];
        head[h::CAM_X..=h::YAW].copy_from_slice(&[350.0, -120.0, -900.0, 170.0, 12.0, -35.0]);
        (head[h::POSE_FROM_MARKERS], head[h::POSE_SIGMA_MM]) = (1.0, 4.5);
        v.draws_room(&json!({}));
        assert!(v.pose(1, &head, None, None).is_none() && !v.has_room(), "no room yet");
        let a = ask_of(&v, "POST", "/mend", &own, mend(Value::Null, by.clone()).to_string().as_bytes());
        assert_eq!((a.status, serde_json::from_slice::<Value>(&a.body).unwrap()["draws"].clone(), v.has_room()), (200, json!(true), true));
        let p = v.pose(1_000_000_000, &head, None, Some(([0.0, 0.7, -0.7, 0.0], 21.5))).unwrap();
        assert_eq!((p.flags, p.room, p.mended, p.size, p.unsure_mm, p.gyro_ms), (Pose::KNOWN | Pose::GYRO, 77, 3, [1440, 1080], 4.5, 21.5));
        assert_eq!((p.lens, p.bend), ([1100.0, 1101.0, 719.5, 539.5], [0.1, -0.2, 0.0, 0.0, 0.05]));
        for (got, want) in p.turn.iter().chain(&p.place).zip([0.929355, -0.070697, -0.14614, 0.331579, 0.259923, 0.161107, 0.959888]) {
            assert!((got - want).abs() < 2e-6, "{p:?}");
        }
        // the speed is that in the room: 30 mm along the tracker's x in a thirtieth of a second
        head[h::CAM_X] += 30.0;
        let q = v.pose(1_033_333_333, &head, None, None).unwrap();
        for (got, want) in q.going.iter().zip([0.8953465, 0.08003, 0.0441570]) {
            assert!((got - want).abs() < 1e-3, "{:?}", q.going);
        }
        assert!(q.turning.iter().all(|r| r.abs() < 1e-5) && q.flags == Pose::KNOWN);
        // lost: the phone hears of it with the very next frame
        head[h::POSE_FROM_MARKERS] = 0.0;
        let p = v.pose(1_066_666_666, &head, None, None).unwrap();
        assert_eq!((p.flags, p.ts_ns, p.room, p.turn), (0, 1_066_666_666, 77, [0.0; 4]));
        head[h::POSE_FROM_MARKERS] = 1.0;
        assert_eq!(v.pose(1_100_000_000, &head, None, None).unwrap().going, [0.0; 3], "and the speed begins anew");
        // a part of the walk nobody has placed yet, and one that is known to lie nowhere
        assert_eq!(v.pose(3, &head, Some(1), None).unwrap().flags, Pose::APART);
        assert_eq!(ask_of(&v, "POST", "/mend", &own, mend(json!(1), Value::Null).to_string().as_bytes()).status, 200);
        assert_eq!(v.pose(3, &head, Some(1), None).unwrap().flags, Pose::APART);
        assert_eq!(ask_of(&v, "POST", "/mend", &own, mend(json!(1), by).to_string().as_bytes()).status, 200);
        assert_eq!(v.pose(3, &head, Some(1), None).unwrap().flags, Pose::KNOWN);
        for bad in [json!({}), mend(Value::Null, json!([[1.0, 0.0, 0.0, 0.0]])), mend(Value::Null, json!([[1, 0, 0], [0, 1, 0], [0, 0, 1]])), json!({"room": -1})] {
            assert_eq!(ask_of(&v, "POST", "/mend", &own, bad.to_string().as_bytes()).status, 400, "{bad}");
        }
        assert_eq!(v.pose(3, &head, Some(1), None).unwrap().flags, Pose::KNOWN, "what is refused changes nothing");
        v.draws_room(&Value::Null);
        assert!(v.pose(3, &head, Some(1), None).is_none());
    }

    #[test]
    fn a_room_goes_to_a_phone_that_draws_it_and_to_the_next_one_anew() {
        use easyscanner_stream::message::Piece;
        let v = View::default();
        let own = [("host", "127.0.0.1:8192")];
        let piece = |number: i32| Piece { number, low: [number as f32, 0.0, 0.0], dots: vec![[1; 8]; 100] };
        let mut body = Vec::new();
        Message::Room(Room { room: 77, side: 0.27, apart: 0.02, pieces: (0..12).map(piece).collect() }).write_payload(&mut body);
        let a = ask_of(&v, "POST", "/room", &own, &body);
        assert_eq!(serde_json::from_slice::<Value>(&a.body).unwrap(), json!({"draws": false, "room": 77, "pieces": 12, "dots": 1200, "waiting": 12}));
        assert!(v.next_of_room(8192, None).is_none(), "nobody draws it");
        v.draws_room(&json!({}));
        // looking along x from 6: what lies about 7.2 comes in turn with what has waited longest
        let seen = Pose { flags: Pose::KNOWN, turn: [0.5, -0.5, 0.5, -0.5], place: [6.0, 0.0, 0.0], ..Pose::default() };
        let r = v.next_of_room(8192, Some(&seen)).unwrap();
        assert_eq!(r.pieces.iter().map(|p| p.number).take(4).collect::<Vec<_>>(), [0, 7, 1, 8]);
        assert_eq!(v.next_of_room(8192, None).unwrap().pieces.len(), 12 - r.pieces.len());
        assert!(v.next_of_room(8192, None).is_none());
        v.phone_is_new(|_| false);
        assert!(v.next_of_room(8192, None).is_none(), "whether it draws is not known yet");
        v.draws_room(&json!({}));
        assert_eq!(v.next_of_room(8192, None).unwrap().pieces.len(), 9);
        assert_eq!(ask_of(&v, "POST", "/room", &own, &body[..40]).status, 400);
        assert_eq!(ask_of(&v, "POST", "/room", &[("host", "127.0.0.1:8192"), ("origin", "null")], &body).status, 403);
    }

    #[test]
    fn who_draws_the_room_hears_where_the_phone_is_and_gives_its_pictures() {
        let v = View::default();
        let own = [("host", "127.0.0.1:8192")];
        let went = Arc::new(Mutex::new(Vec::new()));
        let w = went.clone();
        v.phone_is_new(move |p| {
            w.lock().unwrap().push(p.number);
            true
        });
        v.draws_room(&json!({"look": "model", "film": {"key": false, "ahead_ms": 71.5}}));
        assert_eq!(ask_of(&v, "POST", "/mend", &own, mend(Value::Null, json!([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])).to_string().as_bytes()).status, 200);
        let mut head = vec![0.0f32; h::LEN];
        head[h::POSE_FROM_MARKERS] = 1.0;
        v.pose(7, &head, None, None).unwrap();
        let e: Value = serde_json::from_slice(&ask_of(&v, "GET", "/eye", &own, &[]).body).unwrap();
        assert!(e["film"] == json!(true) && e["ahead_ms"] == 71.5 && e["pose"]["ts_ns"] == 7 && e["pose"]["known"] == json!(true) && e["pose"]["lens"]["fx"] == 1100.0, "{e}");
        let mut b = Vec::new();
        Message::Picture(Picture { flags: Picture::KEY, number: 4, data: vec![1], ..Picture::default() }).write_payload(&mut b);
        let a = ask_of(&v, "POST", "/picture", &own, &b);
        assert_eq!((a.status, serde_json::from_slice::<Value>(&a.body).unwrap()), (200, json!({"film": true, "sent": true, "key": false})));
        assert_eq!(*went.lock().unwrap(), [4]);
        assert_eq!(ask_of(&v, "POST", "/picture", &own, &[0; 79]).status, 400);
        assert_eq!(ask_of(&v, "POST", "/picture", &[("host", "127.0.0.1:8192"), ("origin", "null")], &b).status, 403);
    }

    #[test]
    fn only_a_program_of_this_pc_is_answered() {
        let v = View::default();
        let ask = |host: &str| ask_of(&v, "GET", "/frame", &[("host", host)], &[]).status;
        for own in ["127.0.0.1:8192", "localhost:8192", "127.0.0.1"] {
            assert_eq!(ask(own), 204, "{own}");
        }
        for other in ["127.0.0.1.example.com:8192", "localhost.example.com", "example.com:8192", ""] {
            assert_eq!(ask(other), 403, "{other}");
        }
    }
}
