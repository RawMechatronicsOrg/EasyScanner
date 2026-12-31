//! What the phone draws over its own picture (docs/STREAM.md, "`POSE`" and
//! "`ROOM`"), on the host's side: a [`Shelf`] keeps the newest of every piece
//! of the room and says which go next, a few at a time; a [`Way`] tells from
//! the last poses how fast the camera goes and turns, by which the phone
//! moves a pose on to the picture it has.

use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::message::{Piece, Room};

/// At most so many bytes in one `ROOM`, but for a piece that alone has more.
pub const AT_ONCE: usize = 8 << 10;
/// A piece of more dots, or a room of more pieces or dots, is not kept: none that is thinned to 2 cm comes near it.
pub const MOST_IN_PIECE: usize = 4096;
pub const MOST_PIECES: usize = 1 << 16;
pub const MOST_DOTS: usize = 4 << 20;

/// The newest of every piece of a room, and what a phone does not have yet.
#[derive(Default)]
pub struct Shelf {
    room: u32,
    side: f32,
    apart: f32,
    pieces: HashMap<i32, (u64, Piece)>,
    /// What the phone lacks, that which has waited longest first: the version of a piece, and its number.
    waiting: BTreeMap<u64, i32>,
    version: u64,
    dots: usize,
    turn: bool,
}

impl Shelf {
    /// The pieces of `r`, each in the place of the one with its number. Another room than the one before: that is forgotten. `Err` says
    /// what is not kept.
    pub fn put(&mut self, r: Room) -> Result<(), String> {
        let sizes = [r.side, r.apart].into_iter().chain(r.pieces.iter().flat_map(|p| p.low));
        if sizes.into_iter().any(|v| !v.is_finite()) || r.side <= 0.0 || r.apart <= 0.0 {
            return Err("a size or a place that is none".into());
        }
        if r.room != self.room {
            *self = Shelf { room: r.room, version: self.version, ..Shelf::default() };
        }
        (self.side, self.apart) = (r.side, r.apart);
        for p in r.pieces {
            let had = self.pieces.get(&p.number).map_or(0, |(_, p)| p.dots.len());
            if p.dots.len() > MOST_IN_PIECE || self.dots - had + p.dots.len() > MOST_DOTS || (self.pieces.len() >= MOST_PIECES && !self.pieces.contains_key(&p.number)) {
                return Err(format!("piece {} of {} dots: the room is too large for a phone", p.number, p.dots.len()));
            }
            if p.dots.is_empty() && had == 0 {
                continue; // nothing was there, and nothing is; or it is known already that it is empty
            }
            self.version += 1;
            self.dots = self.dots - had + p.dots.len();
            if let Some((v, _)) = self.pieces.insert(p.number, (self.version, p.clone())) {
                self.waiting.remove(&v);
            }
            self.waiting.insert(self.version, p.number);
        }
        Ok(())
    }

    /// Another connection: all of it waits, that a piece is empty now too. The phone may still have what it had of this room before.
    pub fn begin(&mut self) {
        self.waiting = self.pieces.iter().map(|(n, (v, _))| (*v, *n)).collect();
    }

    /// The room's number.
    pub fn room(&self) -> u32 {
        self.room
    }

    /// Pieces that have dots, these dots, and how many of the pieces wait.
    pub fn counts(&self) -> (usize, usize, usize) {
        (self.pieces.values().filter(|(_, p)| !p.dots.is_empty()).count(), self.dots, self.waiting.len())
    }

    /// What goes to the phone next, no more than `most` bytes; `None` when it has all, or `most` is too little for what is next. In turn those that lie nearest to
    /// `near` (m), which is what somebody looks at, and those that have waited longest, which come to nobody's sight otherwise.
    pub fn next(&mut self, most: usize, near: Option<[f32; 3]>) -> Option<Room> {
        let mut out = Vec::new();
        let mut left = most.min(AT_ONCE).saturating_sub(Room::HEAD);
        while !self.waiting.is_empty() {
            let far = |p: &Piece, at: [f32; 3]| (0..3).map(|i| (p.low[i] + self.side / 2.0 - at[i]).powi(2)).sum::<f32>();
            let version = match near.filter(|_| self.turn) {
                Some(at) => {
                    let by = |n: &i32| far(&self.pieces[n].1, at);
                    self.waiting.iter().min_by(|a, b| by(a.1).total_cmp(&by(b.1))).map(|(v, _)| *v)
                }
                None => self.waiting.keys().next().copied(),
            }?;
            let number = self.waiting[&version];
            let bytes = self.pieces[&number].1.bytes();
            // one that is larger than a message goes alone, when there is room for all that may be on its way
            if bytes > left && !(out.is_empty() && bytes > AT_ONCE - Room::HEAD && most >= AT_ONCE) {
                break;
            }
            self.waiting.remove(&version);
            self.turn = !self.turn;
            left = left.saturating_sub(bytes);
            out.push(self.pieces[&number].1.clone());
        }
        (!out.is_empty()).then_some(Room { room: self.room, side: self.side, apart: self.apart, pieces: out })
    }
}

type Quat = [f64; 4];

fn turned(a: Quat, b: Quat) -> Quat {
    let [w, x, y, z] = a;
    let [p, q, r, s] = b;
    [w * p - x * q - y * r - z * s, w * q + x * p + y * s - z * r, w * r - x * s + y * p + z * q, w * s + x * r - y * q + z * p]
}

/// How fast the camera goes and turns, from its last poses.
#[derive(Default)]
pub struct Way {
    /// Time, ns; camera to room; place, m.
    last: VecDeque<(i64, Quat, [f64; 3])>,
}

impl Way {
    /// Over at least so long, ns, which is one frame of thirty: longer tells of what the hand did before. On a recorded walk what was moved on by 133 ms so was 14 px off at
    /// 95 %, by the speed of two frames 16, by that of three 17.
    const OVER: i64 = 30_000_000;
    /// A hole of so long, or a step of so much, and it begins anew.
    const HOLE: i64 = 150_000_000;
    const STEP_M: f64 = 0.15;

    /// The pose at `ts_ns`; -> m/s in the room, rad/s about the camera's axes, both 0 while nothing is known.
    pub fn step(&mut self, ts_ns: i64, turn: Quat, place: [f64; 3]) -> ([f32; 3], [f32; 3]) {
        let off = |a: [f64; 3], b: [f64; 3]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt();
        if self.last.back().is_some_and(|l| ts_ns <= l.0 || ts_ns - l.0 > Self::HOLE || off(place, l.2) > Self::STEP_M) {
            self.last.clear();
        }
        while self.last.len() > 1 && ts_ns - self.last[1].0 >= Self::OVER {
            self.last.pop_front();
        }
        let speeds = self.last.front().map_or_else(Default::default, |&(t, q, c)| {
            let dt = (ts_ns - t) as f64 / 1e9;
            let mut d = turned([q[0], -q[1], -q[2], -q[3]], turn);
            if d[0] < 0.0 {
                d = d.map(|v| -v);
            }
            let s = d[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
            let k = if s < 1e-9 { 2.0 } else { 2.0 * s.atan2(d[0]) / s };
            ([0, 1, 2].map(|i| ((place[i] - c[i]) / dt) as f32), [1, 2, 3].map(|i| (d[i] * k / dt) as f32))
        });
        self.last.push_back((ts_ns, turn, place));
        speeds
    }

    pub fn forget(&mut self) {
        self.last.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(number: i32, dots: usize) -> Piece {
        Piece { number, low: [number as f32 * 0.24, 0.0, 0.0], dots: vec![[number as u8; 8]; dots] }
    }

    fn room(room: u32, pieces: Vec<Piece>) -> Room {
        Room { room, side: 0.27, apart: 0.02, pieces }
    }

    fn numbers(r: Option<Room>) -> Vec<i32> {
        r.map_or_else(Vec::new, |r| r.pieces.iter().map(|p| p.number).collect())
    }

    #[test]
    fn a_phone_gets_all_of_it_once_and_what_changes_again() {
        let mut s = Shelf::default();
        s.put(room(5, (0..200).map(|i| piece(i, 100)).collect())).unwrap();
        let (mut got, mut n) = (Vec::new(), 0);
        while let Some(r) = s.next(AT_ONCE, Some([24.0, 0.0, 0.0])) {
            assert!((r.room, r.side, r.apart) == (5, 0.27, 0.02) && Room::HEAD + r.pieces.iter().map(Piece::bytes).sum::<usize>() <= AT_ONCE);
            got.extend(r.pieces.iter().map(|p| p.number));
            n += 1;
        }
        assert_eq!(n, 23, "nine pieces of 820 bytes in each");
        // the one that waited longest, and the one nearest to where somebody looks, in turn
        assert_eq!(got[..6], [0, 99, 1, 100, 2, 98]);
        got.sort();
        assert_eq!(got, (0..200).collect::<Vec<_>>());
        assert_eq!(s.counts(), (200, 20_000, 0));
        s.put(room(5, vec![piece(7, 30), piece(7, 40), piece(3, 0), piece(500, 0)])).unwrap();
        assert_eq!(s.counts(), (199, 19_840, 2));
        let r = s.next(AT_ONCE, None).unwrap();
        assert_eq!(r.pieces, vec![piece(7, 40), piece(3, 0)], "the newest of each, the emptied one too, and of the one that never was nothing");
        assert_eq!((s.next(AT_ONCE, None), s.counts()), (None, (199, 19_840, 0)));
        // another connection: all that is there, and that the piece is empty: the phone may have it still, from before
        s.begin();
        assert_eq!(s.counts().2, 200);
        let mut again = Vec::new();
        while let Some(r) = s.next(AT_ONCE, None) {
            again.extend(r.pieces);
        }
        assert!(again.contains(&piece(3, 0)) && again.len() == 200);
        // emptied while the phone was away: it hears of it when it is back, and once
        s.put(room(5, vec![piece(4, 0)])).unwrap();
        s.begin();
        s.put(room(5, vec![piece(4, 0)])).unwrap();
        let told: Vec<_> = std::iter::from_fn(|| s.next(AT_ONCE, None)).flat_map(|r| r.pieces).filter(|p| p.number == 4).collect();
        assert_eq!((told, s.counts()), (vec![piece(4, 0)], (198, 19_740, 0)));
    }

    #[test]
    fn a_large_piece_goes_alone_and_only_when_there_is_room() {
        let mut s = Shelf::default();
        s.put(room(1, vec![piece(1, 2000), piece(2, 10)])).unwrap();
        assert_eq!(numbers(s.next(100, None)), Vec::<i32>::new());
        assert_eq!(numbers(s.next(AT_ONCE - 1, None)), Vec::<i32>::new());
        assert_eq!(numbers(s.next(AT_ONCE, None)), vec![1]);
        assert_eq!(numbers(s.next(AT_ONCE, None)), vec![2]);
    }

    #[test]
    fn another_room_forgets_the_one_before_and_what_is_none_is_refused() {
        let mut s = Shelf::default();
        s.put(room(1, vec![piece(1, 5), piece(2, 5)])).unwrap();
        s.put(room(2, vec![piece(9, 5)])).unwrap();
        assert_eq!((s.room(), s.counts()), (2, (1, 5, 1)));
        assert_eq!(numbers(s.next(AT_ONCE, None)), vec![9]);
        assert!(s.put(room(2, vec![piece(1, MOST_IN_PIECE + 1)])).is_err());
        assert!(s.put(Room { side: f32::NAN, ..room(2, vec![]) }).is_err() && s.put(Room { apart: 0.0, ..room(2, vec![]) }).is_err());
        let nowhere = Piece { low: [0.0, f32::INFINITY, 0.0], ..piece(1, 1) };
        assert!(s.put(room(2, vec![nowhere])).is_err());
        assert_eq!(s.counts(), (1, 5, 0));
    }

    #[test]
    fn the_speeds_are_those_of_an_even_way() {
        let mut w = Way::default();
        let (rate, go) = ([0.3, -0.5, 0.2], [0.2, 0.1, -0.4]);
        let angle = (rate.iter().map(|v: &f64| v * v).sum::<f64>()).sqrt();
        let at = |i: i64| {
            let t = i as f64 / 30.0;
            let (s, c) = (angle * t / 2.0).sin_cos();
            // from somewhere else than no turn at all
            let q = turned([0.5, 0.5, -0.5, 0.5], [c, rate[0] / angle * s, rate[1] / angle * s, rate[2] / angle * s]);
            (i * 1_000_000_000 / 30, q, go.map(|v| 1.0 + v * t))
        };
        for i in 0..10 {
            let (t, q, c) = at(i);
            // the sign of a quaternion says nothing
            let (g, r) = w.step(t, if i % 2 == 0 { q } else { q.map(|v| -v) }, c);
            let want = if i == 0 { 0.0 } else { 1.0 };
            for k in 0..3 {
                assert!((g[k] as f64 - want * go[k]).abs() < 1e-4 && (r[k] as f64 - want * rate[k]).abs() < 1e-4, "{i}: {g:?} {r:?}");
            }
        }
        // after a hole, and after a jump, nothing is known
        let (t, q, c) = at(20);
        assert_eq!(w.step(t, q, c), ([0.0; 3], [0.0; 3]));
        let (t, q, _) = at(21);
        assert_eq!(w.step(t, q, [9.0; 3]), ([0.0; 3], [0.0; 3]));
    }
}
