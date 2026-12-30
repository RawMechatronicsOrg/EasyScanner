//! What a running `easyscanner-host live` or `replay` sees, for a program on
//! this PC: the newest frame with what the engine found in it, and the cloud
//! (docs/REMOTE.md). On a port of 127.0.0.1, to be read only.
//!
//! `GET /frame?after=<ts_ns>`, with `&full=1` at the picture's own size, and
//! `GET /cloud?have=<n>`: as [`View::newest`] and [`View::newest_cloud`] give
//! them, `204` when there is nothing newer.

use std::net::{Ipv4Addr, TcpListener};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use easyscanner_engine::h;
use serde_json::{Value, json};

use crate::decode::halved;
use crate::http::{Answer, Request, Server};
use crate::yuv::{Colour, Range};

/// The newest there is. Nothing is kept until somebody has asked once.
#[derive(Default)]
pub struct View {
    asked: AtomicBool,
    now: Mutex<Now>,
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
        if !(r.path == "/cloud" && matches!(a.status, 200 | 204)) {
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
    let number = |k: &str| r.query(k).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
    let found = match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/frame") => view.newest(number("after"), number("full") == 1),
        ("GET", "/cloud") => view.newest_cloud(number("have") as u64),
        _ => return Answer::error(404, "GET /frame or /cloud"),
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
        let mut get = |path: &str| {
            let r = c.request("GET", path, None, std::time::Duration::from_secs(5)).unwrap();
            let head = r.body.split(|b| *b == b'\n').next().map_or(json!(null), |h| serde_json::from_slice(h).unwrap_or(json!(null)));
            (r.status, head, r.body.len())
        };
        assert_eq!((get("/frame").0, get("/frame?eye=b").0), (204, 204));
        for (v, ts) in views.iter().zip([7, 9]) {
            v.frame(ts, (2, 2), vec![5; 6], Colour::CAMERA, &[], None);
            v.cloud(vec![0.0; 4]);
        }
        assert_eq!((&get("/frame").1["ts_ns"], &get("/frame?eye=a").1["ts_ns"], &get("/frame?eye=b&full=1").1["ts_ns"]), (&json!(7), &json!(7), &json!(9)));
        assert_eq!(get("/frame?eye=b&after=9").0, 204);
        let (status, head, len) = get("/cloud?have=1");
        assert_eq!((status, &head["cloud"], &head["dots"], len), (200, &json!(4), &json!(2), head.to_string().len() + 1 + 32));
        assert_eq!(get("/cloud?have=4").0, 204);
        joins.store(false, Ordering::SeqCst);
        assert_eq!(get("/cloud?have=0").1["cloud"], 1, "a's own where nothing joins them");
    }

    #[test]
    fn only_a_program_of_this_pc_is_answered() {
        let v = View::default();
        let ask = |host: &str| {
            let headers = vec![("host".to_string(), host.to_string())];
            answer(&v, &Request { method: "GET".into(), path: "/frame".into(), query: Vec::new(), headers, body: Vec::new(), arrived: std::time::Instant::now() }).status
        };
        for own in ["127.0.0.1:8192", "localhost:8192", "127.0.0.1"] {
            assert_eq!(ask(own), 204, "{own}");
        }
        for other in ["127.0.0.1.example.com:8192", "localhost.example.com", "example.com:8192", ""] {
            assert_eq!(ask(other), 403, "{other}");
        }
    }
}
