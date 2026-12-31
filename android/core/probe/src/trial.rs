//! A room and a way through it that were made up or recorded, given to a phone as the live host gives its own (docs/STREAM.md, "`POSE`",
//! "`ROOM`"), so that the phone's drawing can be tried and measured without a scan: `--trial FILE`.
//!
//! The file is lines of JSON, one of them followed by bytes. `t`: s since the stream's first frame; the rooms among themselves are in the order of it, and so
//! are the others:
//!
//! ```text
//! {"lens": {"width", "height", "fx", "fy", "cx", "cy", "dist": [5]}}      optional, at the beginning; else the phone's own guess
//! {"t": 0.0, "q": [w, x, y, z], "at": [x, y, z], "mended": 0}             where the camera is, camera to room, m
//! {"t": 1.0, "lost": true}    {"t": 1.5, "apart": true}                   from here on it is not known
//! {"t": 2.0, "silent": true}  {"t": 2.0, "late_ms": 300}                  no pose is sent; poses are sent so much later than they would be
//! {"t": 0.0, "room": n}\n<n bytes>                                        the payload of a ROOM
//! ```
//!
//! Between two poses the way goes on evenly. `research/ar/trial.py` writes such files.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use easyscanner_stream::film::Film;
use easyscanner_stream::link::Sender;
use easyscanner_stream::message::{Json, Message, Pose, Room, ty};
use easyscanner_stream::room::{Shelf, Way};
use serde_json::Value;

/// From a frame's arrival to its pose's sending, ms: what decoding and the engine take on a host (research/ar/README.md).
const HOST_MS: f64 = 60.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum At {
    Known { q: [f64; 4], c: [f64; 3], mended: u32 },
    Lost,
    Apart,
    Silent,
}

/// The file, read.
#[derive(Default)]
pub struct Script {
    way: Vec<(f64, At)>,
    late: Vec<(f64, f64)>,
    rooms: VecDeque<(f64, Room)>,
    lens: Option<([u32; 2], [f32; 4], [f32; 5])>,
}

fn numbers<const N: usize>(v: &Value) -> Option<[f64; N]> {
    v.as_array()?.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok()
}

fn lens(v: &Value) -> Option<([u32; 2], [f32; 4], [f32; 5])> {
    let n = |k: &str| v[k].as_f64();
    let l = [n("fx")?, n("fy")?, n("cx")?, n("cy")?].map(|v| v as f32);
    Some(([n("width")? as u32, n("height")? as u32], l, numbers::<5>(&v["dist"])?.map(|v| v as f32)))
}

impl Script {
    pub fn read(file: &Path) -> Result<Script, String> {
        let b = std::fs::read(file).map_err(|e| format!("{}: {e}", file.display()))?;
        Script::parse(&b).map_err(|e| format!("{}: {e}", file.display()))
    }

    fn parse(b: &[u8]) -> Result<Script, String> {
        let (mut s, mut i, mut line) = (Script::default(), 0, 0);
        while i < b.len() {
            let end = b[i..].iter().position(|c| *c == b'\n').map_or(b.len(), |n| i + n);
            line += 1;
            let bad = |why: &str| format!("record {line}: {why}");
            let v: Value = serde_json::from_slice(&b[i..end]).map_err(|e| bad(&e.to_string()))?;
            i = (end + 1).min(b.len());
            if !v["lens"].is_null() {
                s.lens = Some(lens(&v["lens"]).ok_or(bad("a lens needs its seven keys"))?);
                continue;
            }
            let t = v["t"].as_f64().ok_or(bad("no t"))?;
            if let Some(n) = v["room"].as_u64() {
                let bytes = b.get(i..i + n as usize).ok_or(bad("the file ends in a room"))?;
                i += n as usize;
                match Message::decode(ty::ROOM, bytes) {
                    Ok(Some(Message::Room(r))) => s.rooms.push_back((t, r)),
                    other => return Err(bad(&format!("not a ROOM: {other:?}"))),
                }
            } else if let Some(ms) = v["late_ms"].as_f64() {
                s.late.push((t, ms));
            } else {
                let flag = |k: &str| v[k].as_bool() == Some(true);
                let at = if flag("lost") {
                    At::Lost
                } else if flag("apart") {
                    At::Apart
                } else if flag("silent") {
                    At::Silent
                } else {
                    let (Some(q), Some(c)) = (numbers(&v["q"]), numbers(&v["at"])) else { return Err(bad("neither a place nor a room")) };
                    At::Known { q, c, mended: v["mended"].as_u64().unwrap_or(0) as u32 }
                };
                s.way.push((t, at));
            }
        }
        if s.way.is_empty() {
            return Err("no way in it".into());
        }
        Ok(s)
    }

    /// Where the camera is at `t`: between two known places on the way from one to the other.
    fn at(&self, t: f64) -> At {
        let i = self.way.partition_point(|w| w.0 <= t).max(1) - 1;
        let (t0, a) = self.way[i];
        if let (At::Known { q, c, mended }, Some(&(t1, At::Known { q: r, c: d, mended: m }))) = (a, self.way.get(i + 1))
            && m == mended
        {
            let k = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            let sign = if (0..4).map(|i| q[i] * r[i]).sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
            let p: [f64; 4] = std::array::from_fn(|i| q[i] * (1.0 - k) + sign * r[i] * k);
            let n = p.iter().map(|v| v * v).sum::<f64>().sqrt();
            return At::Known { q: p.map(|v| v / n), c: std::array::from_fn(|i| c[i] * (1.0 - k) + d[i] * k), mended };
        }
        a
    }

    fn late(&self, t: f64) -> f64 {
        self.late[..self.late.partition_point(|w| w.0 <= t)].last().map_or(0.0, |w| w.1)
    }
}

/// The host's part of it, for one stream.
pub struct Trial {
    /// Of who draws the room for the phone.
    pub film: Arc<Film>,
    state: Mutex<State>,
    cv: Condvar,
}

struct State {
    script: Script,
    began: Option<i64>,
    shelf: Shelf,
    way: Way,
    lens: ([u32; 2], [f32; 4], [f32; 5]),
    draws: bool,
    /// Poses on their way through the engine that is not there: when each is ready.
    ready: VecDeque<(Instant, Pose, Sender)>,
    over: bool,
    /// Poses and pieces sent.
    sent: (u64, u64),
}

impl Trial {
    pub fn start(script: Script) -> Arc<Trial> {
        let state = State {
            script,
            began: None,
            shelf: Shelf::default(),
            way: Way::default(),
            lens: Default::default(),
            draws: false,
            ready: VecDeque::new(),
            over: false,
            sent: (0, 0),
        };
        let t = Arc::new(Trial { film: Arc::default(), state: Mutex::new(state), cv: Condvar::new() });
        let me = t.clone();
        std::thread::spawn(move || me.send());
        t
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A phone's `HELLO`: it has nothing yet.
    pub fn connected(&self, hello: &Json) {
        let mut s = self.lock();
        s.draws = false;
        s.shelf.begin();
        s.lens = s.script.lens.or_else(|| guess(hello)).unwrap_or(([1440, 1080], [1100.0, 1100.0, 719.5, 539.5], [0.0; 5]));
    }

    /// What the phone sent, after it was noted.
    pub fn message(&self, m: &Told, tx: &Sender) {
        let mut s = self.lock();
        match m {
            Told::Frame(ts) => {
                let began = *s.began.get_or_insert(*ts);
                let t = (ts - began) as f64 / 1e9;
                while s.script.rooms.front().is_some_and(|r| r.0 <= t) {
                    let (_, r) = s.script.rooms.pop_front().unwrap();
                    if let Err(e) = s.shelf.put(r) {
                        eprintln!("trial: {e}");
                    }
                }
                let at = s.script.at(t);
                if at == At::Silent || !s.draws {
                    return;
                }
                let (size, lens, bend) = s.lens;
                let mut p = Pose { ts_ns: *ts, room: s.shelf.room(), size, lens, bend, unsure_mm: 3.0, ..Pose::default() };
                match at {
                    At::Known { q, c, mended } => {
                        (p.going, p.turning) = s.way.step(*ts, q, c);
                        (p.flags, p.turn, p.place, p.mended) = (Pose::KNOWN, q.map(|v| v as f32), c.map(|v| v as f32), mended);
                    }
                    At::Apart => p.flags = Pose::APART,
                    _ => {}
                }
                if p.flags != Pose::KNOWN {
                    s.way.forget();
                }
                let due = Instant::now() + Duration::from_secs_f64((HOST_MS + s.script.late(t)) / 1e3);
                s.ready.push_back((due, p, tx.clone()));
                self.cv.notify_all();
            }
            Told::Status(layer) => {
                s.draws = !layer.is_null();
                self.film.told(layer);
            }
            Told::ClockDone => s.more(tx, None),
        }
    }

    fn send(&self) {
        let mut s = self.lock();
        while !s.over {
            let Some(due) = s.ready.front().map(|r| r.0) else {
                s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            let left = due.saturating_duration_since(Instant::now());
            if !left.is_zero() {
                s = self.cv.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0;
                continue;
            }
            let (_, p, tx) = s.ready.pop_front().unwrap();
            s.sent.0 += u64::from(tx.send(Message::Pose(p)));
            self.film.pose(p);
            s.more(&tx, Some(&p));
        }
    }

    /// Poses and pieces of the room that went.
    pub fn end(&self) -> (u64, u64) {
        let mut s = self.lock();
        s.over = true;
        self.cv.notify_all();
        s.sent
    }
}

impl State {
    /// As the live host does it (`core/host/src/view.rs`).
    fn more(&mut self, tx: &Sender, seen: Option<&Pose>) {
        if !self.draws || !tx.accepts(ty::ROOM) {
            return;
        }
        let near = seen.filter(|p| p.flags & Pose::KNOWN != 0).map(|p| {
            let [w, x, y, z] = p.turn;
            let ahead = [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)];
            [0, 1, 2].map(|i| p.place[i] + 1.2 * ahead[i])
        });
        if let left @ 1.. = tx.room_left()
            && let Some(r) = self.shelf.next(left, near)
        {
            self.sent.1 += r.pieces.len() as u64;
            tx.send(Message::Room(r));
        }
    }
}

/// Of a message what the trial asks of it.
pub enum Told {
    /// A `FRAME`, its `ts_ns`.
    Frame(i64),
    /// A `STATUS`: what the phone says of the room over its picture.
    Status(Value),
    ClockDone,
}

impl Told {
    pub fn of(m: &Message) -> Option<Told> {
        match m {
            Message::Frame(f) => f.ts_ns().map(Told::Frame),
            Message::Status(s) => Some(Told::Status(s.get("layer").cloned().unwrap_or_default())),
            Message::ClockDone(_) => Some(Told::ClockDone),
            _ => None,
        }
    }
}

/// The phone's own guess of its lens (`HELLO`'s `engine_camera`), for the film's size.
fn guess(hello: &Json) -> Option<([u32; 2], [f32; 4], [f32; 5])> {
    let (size, l, bend) = lens(&hello.get("engine_camera")?["guess"])?;
    let film = numbers::<2>(&hello.get("camera")?["video_size"])?;
    let (kx, ky) = (film[0] as f32 / size[0] as f32, film[1] as f32 / size[1] as f32);
    Some((film.map(|v| v as u32), [l[0] * kx, l[1] * ky, (l[2] + 0.5) * kx - 0.5, (l[3] + 0.5) * ky - 0.5], bend))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_script_is_read_and_followed() {
        let mut room = Vec::new();
        Message::Room(Room { room: 3, side: 0.27, apart: 0.02, pieces: vec![] }).write_payload(&mut room);
        let mut b = Vec::new();
        for (v, more) in [
            (json!({"lens": {"width": 1440, "height": 1080, "fx": 1100, "fy": 1101, "cx": 719.5, "cy": 539.5, "dist": [0.1, 0, 0, 0, 0]}}), &[][..]),
            (json!({"t": 0.0, "room": room.len()}), &room[..]),
            (json!({"t": 0.0, "q": [1, 0, 0, 0], "at": [0, 0, 1]}), &[]),
            (json!({"t": 1.0, "q": [-1, 0, 0, 0], "at": [1, 0, 1]}), &[]),
            (json!({"t": 2.0, "q": [1, 0, 0, 0], "at": [3, 0, 1], "mended": 1}), &[]),
            (json!({"t": 2.5, "late_ms": 300}), &[]),
            (json!({"t": 3.0, "lost": true}), &[]),
            (json!({"t": 4.0, "apart": true}), &[]),
            (json!({"t": 5.0, "silent": true}), &[]),
        ] {
            b.extend(format!("{v}\n").into_bytes());
            b.extend(more);
        }
        let s = Script::parse(&b).unwrap();
        assert_eq!((s.rooms.len(), s.lens.unwrap().1, s.lens.unwrap().2[0]), (1, [1100.0, 1101.0, 719.5, 539.5], 0.1));
        let At::Known { q, c, mended } = s.at(0.25) else { panic!() };
        assert!((q[0].abs(), mended) == (1.0, 0) && (c[0] - 0.25).abs() < 1e-9, "{q:?} {c:?}");
        // a way that is mended does not go there evenly: it is there at once
        assert_eq!(s.at(1.9), At::Known { q: [-1.0, 0.0, 0.0, 0.0], c: [1.0, 0.0, 1.0], mended: 0 });
        assert!(matches!(s.at(2.2), At::Known { mended: 1, .. }));
        assert_eq!((s.at(3.5), s.at(4.0), s.at(9.0)), (At::Lost, At::Apart, At::Silent));
        assert_eq!((s.late(2.0), s.late(2.6)), (0.0, 300.0));
        for bad in [&b"{}"[..], b"{\"t\": 0}", b"", b"{\"t\": 0, \"room\": 99}\nabc", b"{\"lens\": {}}"] {
            assert!(Script::parse(bad).is_err(), "{}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn the_phones_guess_is_taken_for_the_film() {
        let hello = json!({"camera": {"video_size": [1440, 1080]}, "engine_camera": {"guess": {"fx": 3125.0, "fy": 3125.0, "cx": 2039.5, "cy": 1529.5, "dist": [0, 0, 0, 0, 0], "width": 4080, "height": 3060}}});
        let (size, l, _) = guess(&Json::from_value(hello).unwrap()).unwrap();
        assert_eq!(size, [1440, 1080]);
        assert!((l[0] - 1102.94).abs() < 0.01 && (l[2] - 719.5).abs() < 1e-3 && (l[3] - 539.5).abs() < 1e-3, "{l:?}");
    }
}
