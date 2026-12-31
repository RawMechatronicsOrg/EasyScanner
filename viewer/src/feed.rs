//! What a scan tells of itself (docs/LIVE_FEED.md), read: the state in words and numbers, the pieces of the room, the newest frame.
//!
//! Nothing here fails on what it does not know. A field that is not there, or is of another kind, is not known, and the rest is taken.

use bevy::math::{Mat3, Vec3};
use serde_json::Value;

/// A point as it comes: its place in its piece, which way its surface looks, its colour, and the card that worked it out. 12 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Dot {
    pub at: [u16; 3],
    pub normal: [u8; 2],
    pub colour: [u8; 3],
    pub who: u8,
}

const DOT: usize = size_of::<Dot>();

/// Where the pieces lie. m, z down: the world the walk is in.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub low: Vec3,
    pub pieces: [i64; 3],
    pub side: f32,
    pub cube: f32,
    pub span: f32,
    /// How far apart the points are.
    pub step: f32,
}

impl Grid {
    /// The corner that the places of the points in piece `number` are counted from.
    pub fn corner(&self, number: i32) -> Vec3 {
        let (n, [_, ny, nz]) = (i64::from(number), self.pieces);
        let at = Vec3::new((n / (ny * nz)) as f32, (n / nz % ny) as f32, (n % nz) as f32);
        self.low + at * self.side - Vec3::splat(self.cube)
    }
}

/// The lens of the full picture, px.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub width: f32,
    pub height: f32,
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Worker {
    pub name: String,
    pub card: String,
    pub state: String,
    pub a_second: f32,
    pub pictures: u64,
}

/// The memory of the card that has the room, MB.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Card {
    pub all: f32,
    pub free: f32,
    pub own: f32,
}

/// Which version of docs/LIVE_FEED.md this program knows.
pub const KNOWN: u64 = 1;

/// `/state`. Places are m, z up. `None`: not told.
#[derive(Clone, Debug, Default)]
pub struct State {
    /// The version of docs/LIVE_FEED.md it keeps to.
    pub feed: Option<u64>,
    /// Which room it is: another one, and all that was there is of no use.
    pub out: Option<String>,
    /// Not told where who builds the room does not answer just now, and the guide knows no more than its name.
    pub version: Option<i64>,
    pub grid: Option<Grid>,
    pub points: Option<u64>,
    pub used: Option<u64>,
    pub frames: Option<u64>,
    pub poor: Option<u64>,
    pub held_back: Option<u64>,
    pub walked_m: Option<f32>,
    /// Seconds of the film: now, and when the first pose came.
    pub t: Option<f32>,
    pub since: Option<f32>,
    /// From a frame's coming to its being in the room, the median of the last ones, and how old the newest is of those that are drawn.
    pub behind_ms: Option<f32>,
    pub drawn_ms: Option<f32>,
    pub finishing: Option<f32>,
    pub over: bool,
    /// The room is finished: nothing more will change.
    pub done: bool,
    pub broken: bool,
    pub no_board: bool,
    pub apart: bool,
    pub camera: Option<Vec3>,
    pub ahead: Option<Vec3>,
    pub path: Vec<Vec3>,
    pub lens: Option<Eye>,
    pub workers: Vec<Worker>,
    pub card: Option<Card>,
    /// What the room itself takes, MB; pictures that lack something for the card was full; pictures that reach out of the room.
    pub room_mb: Option<f32>,
    pub full: u64,
    pub outside: u64,
    pub known_again: Option<u64>,
    /// The pieces that were seen little and are worth another visit; `None`: nobody says.
    pub seldom: Option<Vec<i32>>,
    /// How far the laser's points that had no say are from the finished room, mm.
    pub off_mm: Option<f32>,
}

/// JSON as Python writes it: it has `NaN` and `Infinity`, which are none.
pub fn json(b: &[u8]) -> Option<Value> {
    serde_json::from_slice(b).ok().or_else(|| {
        let s = std::str::from_utf8(b).ok()?;
        serde_json::from_str(&s.replace("-Infinity", "null").replace("Infinity", "null").replace("NaN", "null")).ok()
    })
}

fn number(v: &Value) -> Option<f32> {
    v.as_f64().map(|x| x as f32).filter(|x| x.is_finite())
}

fn vec3(v: &Value) -> Option<Vec3> {
    let a = v.as_array().filter(|a| a.len() == 3)?;
    Some(Vec3::new(number(&a[0])?, number(&a[1])?, number(&a[2])?))
}

fn grid(v: &Value) -> Option<Grid> {
    let p = v["pieces"].as_array().filter(|p| p.len() == 3)?;
    let g = Grid {
        low: vec3(&v["low"])?,
        pieces: [p[0].as_i64()?, p[1].as_i64()?, p[2].as_i64()?],
        side: number(&v["side"])?,
        cube: number(&v["cube"])?,
        span: number(&v["span"])?,
        step: number(&v["step"])?,
    };
    // every piece has a number that an i32 holds, or the grid is none
    let all = g.pieces.iter().try_fold(1i64, |a, n| a.checked_mul(*n).filter(|a| *n > 0 && *a <= i64::from(i32::MAX)));
    (all.is_some() && g.side > 0.0 && g.span > 0.0 && g.step > 0.0).then_some(g)
}

fn eye(v: &Value) -> Option<Eye> {
    let n = |k: &str| number(&v[k]);
    Some(Eye { width: n("width")?, height: n("height")?, fx: n("fx")?, fy: n("fy")?, cx: n("cx")?, cy: n("cy")? })
}

impl State {
    /// Whether it may mean something else than this program takes it for.
    pub fn too_new(&self) -> bool {
        self.feed.is_some_and(|f| f > KNOWN)
    }

    pub fn read(b: &[u8]) -> Option<State> {
        let v = json(b).filter(Value::is_object)?;
        let (n, u, yes) = (|k: &str| number(&v[k]), |k: &str| v[k].as_u64(), |k: &str| v[k].as_bool().unwrap_or(false));
        let word = |v: &Value| v.as_str().unwrap_or_default().to_string();
        Some(State {
            feed: u("feed"),
            out: v["out"].as_str().map(str::to_string),
            version: v["version"].as_i64(),
            grid: grid(&v["grid"]),
            points: u("points"),
            used: u("used"),
            frames: u("frames"),
            poor: u("poor"),
            held_back: u("held_back"),
            walked_m: n("walked_m"),
            t: n("t"),
            since: n("since"),
            behind_ms: n("behind_ms"),
            drawn_ms: n("drawn_ms"),
            finishing: n("finishing"),
            over: yes("over"),
            done: !v["size_mm"].is_null() || !v["judged"].is_null(),
            broken: !v["broken"].is_null(),
            no_board: yes("no_board"),
            apart: yes("apart"),
            camera: vec3(&v["camera"]),
            ahead: vec3(&v["ahead"]),
            path: v["path"].as_array().map(|p| p.iter().filter_map(vec3).collect()).unwrap_or_default(),
            lens: eye(&v["lens"]),
            workers: v["workers"].as_array().map(|w| w.as_slice()).unwrap_or_default().iter().map(|w| Worker { name: word(&w["name"]), card: word(&w["card"]), state: word(&w["state"]), a_second: number(&w["a_second"]).unwrap_or(0.0), pictures: w["pictures"].as_u64().unwrap_or(0) }).collect(),
            card: number(&v["card"]["mb"]).map(|all| Card { all, free: number(&v["card"]["free_mb"]).unwrap_or(all), own: number(&v["card"]["own_mb"]).unwrap_or(0.0) }),
            room_mb: number(&v["room"]["mb"]),
            full: v["room"]["full"].as_u64().unwrap_or(0) + u("no_room").unwrap_or(0),
            outside: v["room"]["outside"].as_u64().unwrap_or(0),
            known_again: u("known_again"),
            seldom: v["seldom"].as_array().map(|a| a.iter().filter_map(|n| n.as_i64()?.try_into().ok()).collect()),
            off_mm: number(&v["judged"]["median_mm"]),
        })
    }
}

/// `/now`: the newest frame.
#[derive(Clone, Debug)]
pub struct Now {
    pub n: i64,
    pub sure: bool,
    /// The camera in the room: where it is, m, z up, and its axes, x right, y down, z ahead, as columns.
    pub pose: Option<(Vec3, Mat3)>,
    pub unsure_mm: Option<f32>,
    /// What the laser's line lies on, one end first.
    pub line: Vec<Vec3>,
    pub apart: bool,
}

impl Now {
    pub fn read(b: &[u8]) -> Option<Now> {
        let v = json(b).filter(Value::is_object)?;
        let row = |i: usize| -> Option<[f32; 4]> {
            let r = v["pose"][i].as_array().filter(|r| r.len() == 4)?;
            Some([number(&r[0])?, number(&r[1])?, number(&r[2])?, number(&r[3])?])
        };
        let pose = row(0).zip(row(1)).zip(row(2)).map(|((x, y), z)| {
            let column = |i: usize| Vec3::new(x[i], y[i], z[i]);
            (column(3), Mat3::from_cols(column(0), column(1), column(2)))
        });
        Some(Now {
            n: v["n"].as_i64()?,
            sure: v["sure"].as_bool().unwrap_or(false),
            pose,
            unsure_mm: number(&v["unsure_mm"]),
            line: v["line"].as_array().map(|p| p.iter().filter_map(vec3).collect()).unwrap_or_default(),
            apart: v["apart"].as_bool().unwrap_or(false),
        })
    }
}

/// `/cloud`, or a `room.bin`: the version somebody has who takes it, and the pieces, each with all of its points. An answer that breaks off is none.
pub fn pieces(b: &[u8]) -> Option<(i64, Vec<(i32, Vec<Dot>)>)> {
    let (version, mut rest) = b.split_at_checked(8)?;
    let mut out = Vec::new();
    while !rest.is_empty() {
        let (head, more) = rest.split_at_checked(8)?;
        let int = |i: usize| i32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
        let (dots, more) = more.split_at_checked(usize::try_from(int(4)).ok()?.checked_mul(DOT)?)?;
        out.push((int(0), bytemuck::pod_collect_to_vec(dots)));
        rest = more;
    }
    Some((i64::from_le_bytes(version.try_into().ok()?), out))
}

/// `/cloud` of the host: the preview of a scan of a thing. Its number, and the points, mm in the frame of the board, z down, with how sure each is, 0 to 3.
pub fn preview(b: &[u8]) -> Option<(u64, Vec<[f32; 4]>)> {
    let end = b.iter().position(|c| *c == b'\n')?;
    let j = json(&b[..end])?;
    let dots: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(b[end + 1..].get(..j["dots"].as_u64()? as usize * 16)?);
    Some((j["cloud"].as_u64()?, dots))
}

/// Which way the surface looks, by its two bytes: a direction folded onto an octahedron.
pub fn direction(n: [u8; 2]) -> Vec3 {
    let [x, y] = n.map(|b| f32::from(b) / 127.5 - 1.0);
    let z = 1.0 - x.abs() - y.abs();
    let sign = |a: f32| if a < 0.0 { -1.0 } else { 1.0 };
    (if z < 0.0 { Vec3::new((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y), z) } else { Vec3::new(x, y, z) }).normalize_or_zero()
}

/// From z down to z up and back: half a turn about x.
pub fn up(p: Vec3) -> Vec3 {
    Vec3::new(p.x, -p.y, -p.z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::made;

    #[test]
    fn a_direction_comes_back_from_its_two_bytes() {
        for n in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z, Vec3::new(1.0, -2.0, -0.5), Vec3::new(-0.3, 0.2, 1.0), Vec3::new(-1.0, -1.0, -1.0)] {
            let sum = n.x.abs() + n.y.abs() + n.z.abs();
            let q = n / sum;
            let sign = |a: f32| if a < 0.0 { -1.0 } else { 1.0 };
            let (x, y) = if q.z < 0.0 { ((1.0 - q.y.abs()) * sign(q.x), (1.0 - q.x.abs()) * sign(q.y)) } else { (q.x, q.y) };
            let b = [x, y].map(|a| ((a * 0.5 + 0.5) * 255.0).round() as u8);
            assert!(direction(b).angle_between(n) < 0.02, "{n} {}", direction(b));
        }
    }

    #[test]
    fn an_answer_that_breaks_off_is_none() {
        let g = made::grid(0.05);
        let b = made::cloud(9, &made::room(&g, 0.0));
        let (version, all) = pieces(&b).unwrap();
        assert!(version == 9 && all.iter().map(|(_, d)| d.len()).sum::<usize>() > 1000);
        for cut in [0, 7, 9, 15, 17, b.len() - 1] {
            assert!(pieces(&b[..cut]).is_none(), "{cut}");
        }
        assert_eq!(pieces(&7i64.to_le_bytes()), Some((7, Vec::new())));
        // a number of points that nobody has
        let mut b = 1i64.to_le_bytes().to_vec();
        b.extend((-1i32).to_le_bytes());
        b.extend((-5i32).to_le_bytes());
        assert!(pieces(&b).is_none());
    }

    #[test]
    fn a_state_is_read_though_half_of_it_is_missing_or_odd() {
        let s = State::read(br#"{"out": "D:\\a", "version": 3, "points": "many", "behind_ms": NaN, "walked_m": 2.5, "workers": [{"name": "a"}, 5], "path": [[0, 1, 2], "x"], "grid": {}, "later": [1]}"#).unwrap();
        assert!(s.version == Some(3) && s.points.is_none() && s.behind_ms.is_none() && s.walked_m == Some(2.5) && s.grid.is_none() && !s.done);
        assert!(s.workers.len() == 2 && s.workers[0].name == "a" && s.path == [Vec3::new(0.0, 1.0, 2.0)] && s.card.is_none());
        // a grid whose numbers run over is none
        for pieces in ["[1, 4294967296, 4294967296]", "[2000, 2000, 2000]", "[0, 5, 5]", "[-3, -3, 1]"] {
            let s = State::read(format!(r#"{{"version": 5, "grid": {{"low": [0,0,0], "pieces": {pieces}, "side": 0.2, "cube": 0.01, "span": 0.3, "step": 0.005}}}}"#).as_bytes()).unwrap();
            assert!(s.grid.is_none(), "{pieces}");
        }
        assert!(State::read(b"[]").is_none() && State::read(b"").is_none() && State::read(b"{").is_none());
        let g = made::grid(0.01);
        let s = State::read(&made::state(&g, 4, serde_json::json!({"size_mm": [1, 2, 3], "no_room": 2, "room": {"mb": 200, "full": 3}}))).unwrap();
        assert!(s.grid == Some(g) && s.done && s.full == 5 && s.room_mb == Some(200.0) && s.card.unwrap().own == 3300.0);
    }

    #[test]
    fn a_frame_has_a_pose_or_says_that_it_is_lost() {
        let n = Now::read(br#"{"n": 7, "sure": true, "pose": [[0, 0, 1, 0.5], [-1, 0, 0, 0.25], [0, -1, 0, 1.5]], "unsure_mm": 1.5, "line": [[1, 2, 3]]}"#).unwrap();
        let (at, axes) = n.pose.unwrap();
        assert!(at == Vec3::new(0.5, 0.25, 1.5) && axes.z_axis == Vec3::X && axes.y_axis == Vec3::NEG_Z && n.line == [Vec3::new(1.0, 2.0, 3.0)]);
        let n = Now::read(br#"{"n": 8, "sure": false, "age_ms": 3}"#).unwrap();
        assert!(!n.sure && n.pose.is_none() && n.unsure_mm.is_none());
        assert!(Now::read(b"").is_none());
    }

    #[test]
    fn the_preview_of_a_thing_is_read() {
        let mut b = br#"{"cloud": 5, "dots": 2}"#.to_vec();
        b.push(b'\n');
        b.extend([1.0f32, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 3.0].iter().flat_map(|f| f.to_le_bytes()));
        assert_eq!(preview(&b), Some((5, vec![[1.0, 2.0, 3.0, 0.0], [4.0, 5.0, 6.0, 3.0]])));
        assert!(preview(&b[..b.len() - 1]).is_none());
    }
}
