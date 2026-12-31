//! The room as this program holds it beside the card: what is measured of it, and what a click falls on.
//!
//! **Area.** The scan leaves one point in each column of `step` x `step` that the surface crosses, the columns running along that axis which the surface faces
//! most (scantool/skin.py). So a point stands for `step`² / |n| of surface, n the largest part of its normal: 25 mm² on a wall along the grid, up to 1.7 times
//! as much on one that is askew. What stands twice is counted twice; what was never seen is not counted.
//!
//! **Length, width, height.** Along the walls, not along the board: which way these stand is told by the points whose surface is upright, a quarter turn making no
//! difference, and then within a degree by which way what is there takes the least floor. Along each of the three ways the half per cent of the points that lie furthest out on either side is left out, for a few are always seen through a
//! door or in a mirror. It is the size of what was scanned, not of the room: a wall nobody walked along is not in it.

use std::collections::{BTreeMap, BTreeSet};

use bevy::math::{Vec2, Vec3};

use crate::feed::{Dot, Grid, direction, up};

/// Every so many points one is taken for the size: some 100 000 of a usual room. A prime, for the points stand in rows.
const SOME: usize = 23;
/// So many are enough to see which way the room stands.
const FEW: usize = 6000;
/// Of the points this share is left out on either side.
const OUT: f32 = 0.005;

struct Piece {
    dots: Vec<Dot>,
    corner: Vec3,
    area: f64,
    /// Which way its upright surfaces look, four times the angle, by area; and how much of it is upright.
    walls: Vec2,
    upright: f32,
    some: Vec<Vec3>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Size {
    /// The longer way, the other, and up, m.
    pub length: f32,
    pub width: f32,
    pub height: f32,
    /// The middle, and the lowest and the highest place, m, z up.
    pub middle: Vec3,
    pub low: f32,
    pub high: f32,
    /// Which way the longer side runs, from the x axis, radians.
    pub turn: f32,
}

/// Up to where a surface may reach that begins at `first`, where a look `near` wide falls on it: one that is seen at a slant lies as deep as it is wide there, and more.
fn deep(first: f32, near: f32) -> f32 {
    first + (8.0 * near * first).max(0.03)
}

/// Where most of these end on either side.
fn ends(v: impl Iterator<Item = f32>) -> (f32, f32) {
    let mut v: Vec<f32> = v.collect();
    let k = ((v.len() as f32 * OUT) as usize).min(v.len() - 1);
    let (low, last) = (*v.select_nth_unstable_by(k, f32::total_cmp).1, v.len() - 1 - k);
    (low, *v.select_nth_unstable_by(last, f32::total_cmp).1)
}

/// `turn`, within a degree of it, by which what is there takes the least floor: the two bytes of a normal tell it no better than to a quarter of one.
fn straightened(places: &[Vec3], turn: f32) -> f32 {
    let some: Vec<Vec2> = places.iter().step_by(places.len().div_ceil(FEW)).map(|p| p.truncate()).collect();
    let floor = |turn: f32| {
        let x = Vec2::from_angle(turn);
        let ((a, b), (c, d)) = (ends(some.iter().map(|p| p.dot(x))), ends(some.iter().map(|p| p.dot(x.perp()))));
        (b - a) * (d - c)
    };
    let (mut low, mut high) = (turn - 0.0175, turn + 0.0175);
    for _ in 0..12 {
        let third = (high - low) / 3.0;
        if floor(low + third) < floor(high - third) { high -= third } else { low += third }
    }
    (low + high) / 2.0
}

#[derive(Default)]
pub struct Room {
    grid: Option<Grid>,
    pieces: BTreeMap<i32, Piece>,
    /// Of these the scan says that they were seen little.
    seldom: BTreeSet<i32>,
    dots: usize,
    area: f64,
}

impl Room {
    pub fn clear(&mut self) {
        *self = Room::default();
    }

    /// All pieces go, and others are to come that lie as they did.
    pub fn empty(&mut self) {
        *self = Room { grid: self.grid.take(), ..Room::default() };
    }

    /// Whether the pieces that are there lie as `grid` has them; if not, all of them go.
    pub fn on(&mut self, grid: &Grid) -> bool {
        let same = self.grid.as_ref() == Some(grid);
        if !same {
            self.clear();
            self.grid = Some(grid.clone());
        }
        same
    }

    pub fn dots(&self) -> usize {
        self.dots
    }

    /// m².
    pub fn area(&self) -> f64 {
        self.area
    }

    /// What of the PC's memory the points take, bytes.
    pub fn bytes(&self) -> usize {
        self.pieces.values().map(|p| p.dots.capacity() * size_of::<Dot>() + p.some.capacity() * size_of::<Vec3>()).sum()
    }

    /// A piece in the place of the one before. -> whether it is another than that
    pub fn put(&mut self, number: i32, dots: Vec<Dot>) -> bool {
        let Some(grid) = &self.grid else { return false };
        if self.pieces.get(&number).map_or(dots.is_empty(), |p| p.dots == dots) {
            return false;
        }
        if let Some(p) = self.pieces.remove(&number) {
            self.dots -= p.dots.len();
            self.area -= p.area;
        }
        if dots.is_empty() {
            return true;
        }
        let (corner, k) = (grid.corner(number), grid.span / 65535.0);
        let one = f64::from(grid.step).powi(2);
        let (mut area, mut walls, mut upright) = (0.0, Vec2::ZERO, 0.0);
        for d in &dots {
            let n = direction(d.normal);
            let a = one / f64::from(n.abs().max_element().max(0.5));
            area += a;
            let flat = Vec2::new(n.x, -n.y);
            if n.z.abs() < 0.3 && flat.length_squared() > 0.5 {
                let once = flat.normalize();
                let twice = once.rotate(once);
                walls += twice.rotate(twice) * a as f32;
                upright += a as f32;
            }
        }
        // from another one in each piece, else the first of the rows were taken again and again; of a thing, which is one piece, all
        let every = if grid.pieces == [1, 1, 1] { 1 } else { SOME };
        let some = dots.iter().skip(number.unsigned_abs() as usize % every.min(dots.len())).step_by(every).map(|d| up(corner + Vec3::from(d.at.map(f32::from)) * k)).collect();
        self.dots += dots.len();
        self.area += area;
        self.pieces.insert(number, Piece { dots, corner, area, walls, upright, some });
        true
    }

    /// Which pieces there are.
    pub fn numbers(&self) -> Vec<i32> {
        self.pieces.keys().copied().collect()
    }

    /// Where piece `number` lies, over how much, and its points.
    pub fn piece(&self, number: i32) -> Option<(Vec3, f32, &[Dot])> {
        Some((self.pieces.get(&number)?.corner, self.grid.as_ref()?.span, &self.pieces[&number].dots))
    }

    pub fn seldom(&self, number: i32) -> bool {
        self.seldom.contains(&number)
    }

    /// Which pieces were seen little from now on. -> those of which that is new, or no more so: where each lies, and its points
    pub fn mark(&mut self, seldom: &[i32]) -> Vec<(i32, Vec3, Vec<Dot>)> {
        let now: BTreeSet<i32> = seldom.iter().copied().collect();
        let other = self.seldom.symmetric_difference(&now).filter_map(|n| self.pieces.get(n).map(|p| (*n, p.corner, p.dots.clone()))).collect();
        self.seldom = now;
        other
    }

    /// What share of the surface was seen little.
    pub fn share_seldom(&self) -> f64 {
        self.seldom.iter().filter_map(|n| self.pieces.get(n)).map(|p| p.area).sum::<f64>() / self.area.max(1e-9)
    }

    /// The size of what is there; `None` where that is next to nothing.
    pub fn size(&self) -> Option<Size> {
        let places: Vec<Vec3> = self.pieces.values().flat_map(|p| p.some.iter().copied()).collect();
        if places.len() < 50 {
            return None;
        }
        let (walls, upright) = self.pieces.values().fold((Vec2::ZERO, 0.0), |(w, u), p| (w + p.walls, u + p.upright));
        // with next to no walls, or none that stand square, the board's own axes are as good as any
        let turn = if walls.length() > 0.15 * upright && upright > 0.0 { walls.to_angle() / 4.0 } else { 0.0 };
        let turn = straightened(&places, turn);
        let (x, y) = (Vec2::from_angle(turn), Vec2::from_angle(turn).perp());
        let ((x0, x1), (y0, y1), (z0, z1)) = (ends(places.iter().map(|p| p.truncate().dot(x))), ends(places.iter().map(|p| p.truncate().dot(y))), ends(places.iter().map(|p| p.z)));
        let middle = ((x0 + x1) / 2.0 * x + (y0 + y1) / 2.0 * y).extend((z0 + z1) / 2.0);
        let (a, b) = (x1 - x0, y1 - y0);
        let turn = if a >= b { turn } else { turn + std::f32::consts::FRAC_PI_2 };
        Some(Size { length: a.max(b), width: a.min(b), height: z1 - z0, middle, low: z0, high: z1, turn })
    }

    /// The point a look from `eye` along `ahead` falls on: of the first surface there, that nearest to the way the look goes, and none further from it than `near` times
    /// its range. What turns its back is not there, as it is not drawn. `below`: only what lies lower.
    pub fn hit(&self, eye: Vec3, ahead: Vec3, near: f32, below: f32) -> Option<Vec3> {
        let grid = self.grid.as_ref()?;
        let (from, along, k) = (up(eye), up(ahead.normalize_or_zero()), grid.span / 65535.0);
        let round = grid.span * 0.87;
        let (mut first, mut met) = (f32::MAX, Vec::new());
        for p in self.pieces.values() {
            let to = p.corner + Vec3::splat(grid.span / 2.0) - from;
            let far = to.dot(along);
            if far < -round || far - round > deep(first, near) || (to - far * along).length() > round + near * far.max(0.0) {
                continue;
            }
            for d in &p.dots {
                let to = p.corner + Vec3::from(d.at.map(f32::from)) * k - from;
                let z = to.dot(along);
                let aside = (to - z * along).length();
                if z < 0.05 || aside > near * z || direction(d.normal).dot(along) > 0.0 && d.normal != [0, 0] || from.z + to.z < -below {
                    continue;
                }
                first = first.min(z);
                met.push((z, aside, from + to));
            }
        }
        met.iter().filter(|m| m.0 <= deep(first, near)).min_by(|a, b| a.1.total_cmp(&b.1)).map(|m| up(m.2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::made;

    fn of(turn: f32, step: f32) -> Room {
        let grid = made::grid(step);
        let mut r = Room::default();
        r.on(&grid);
        for (number, dots) in made::room(&grid, turn) {
            assert!(r.put(number, dots));
        }
        r
    }

    #[test]
    fn a_room_of_known_size_is_measured_right_however_it_stands_to_the_grid() {
        let s = made::SIZE;
        let true_area = f64::from(2.0 * (s.x * s.y + s.y * s.z + s.z * s.x));
        for turn in [0.0, 0.2, 0.7, -0.5, 1.4] {
            let r = of(turn, 0.01);
            let z = r.size().unwrap();
            assert!((z.length - s.x).abs() < 0.012 && (z.width - s.y).abs() < 0.012 && (z.height - s.z).abs() < 0.012, "{turn}: {z:?}");
            assert!((r.area() / true_area - 1.0).abs() < 0.01, "{turn}: {} of {true_area} m²", r.area());
            assert!(z.middle.length() < 0.01 && (z.low + 1.25).abs() < 0.012);
            // the longer side runs as the room was turned, seen with z up the other way round
            let off = (z.turn + turn).rem_euclid(std::f32::consts::PI);
            assert!(off < 0.01 || off > std::f32::consts::PI - 0.01, "{turn}: {off}");
        }
    }

    #[test]
    fn what_is_seen_through_the_door_does_not_make_it_larger() {
        let mut r = of(0.3, 0.02);
        let before = r.size().unwrap();
        let n = r.dots() / 400;
        assert!(r.put(3, vec![Dot { at: [0, 0, 0], normal: [128, 128], ..Dot::default() }; n]));
        let z = r.size().unwrap();
        assert!((z.length - before.length).abs() < 0.03 && (z.height - before.height).abs() < 0.03, "{z:?}");
    }

    #[test]
    fn a_piece_that_comes_again_is_counted_once_and_one_that_is_empty_goes() {
        let (grid, mut r) = (made::grid(0.02), of(0.0, 0.02));
        let (n, area, all) = (r.dots(), r.area(), made::room(&grid, 0.0));
        let (number, dots) = all.iter().next().unwrap();
        assert!(!r.put(*number, dots.clone()), "it is the same");
        assert!(r.put(*number, dots[1..].to_vec()) && r.dots() == n - 1 && r.area() < area);
        assert!(r.put(*number, dots.clone()) && r.dots() == n && (r.area() - area).abs() < 1e-6);
        for number in all.keys() {
            assert!(r.put(*number, Vec::new()));
        }
        assert!(r.dots() == 0 && r.area().abs() < 1e-6 && r.size().is_none() && !r.put(5, Vec::new()));
    }

    #[test]
    fn what_was_seen_little_is_marked_and_only_what_is_new_of_it_is_told() {
        let mut r = of(0.0, 0.02);
        let all: Vec<i32> = r.pieces.keys().copied().collect();
        assert_eq!(r.mark(&all[..3]).iter().map(|p| p.0).collect::<Vec<_>>(), all[..3]);
        assert!(r.mark(&all[..3]).is_empty() && r.seldom(all[2]) && !r.seldom(all[3]));
        let other = r.mark(&[all[1], all[2], all[4], -7]);
        assert_eq!(other.iter().map(|p| p.0).collect::<Vec<_>>(), [all[0], all[4]]);
        assert!(!other[0].2.is_empty() && r.share_seldom() > 0.0 && r.share_seldom() < 0.2);
        r.mark(&all);
        assert!((r.share_seldom() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn another_grid_is_another_room() {
        let mut r = of(0.0, 0.02);
        assert!(r.on(&made::grid(0.02)) && r.dots() > 0);
        assert!(!r.on(&made::grid(0.01)) && r.dots() == 0);
    }

    #[test]
    fn a_look_falls_on_the_wall_before_it_and_not_on_the_back_of_one() {
        let r = of(0.0, 0.01);
        let to = Vec3::new(1.0, 0.2, 0.1);
        let p = r.hit(Vec3::ZERO, to, 0.012, 9.0).unwrap();
        assert!((p.x - 2.0).abs() < 0.001 && (p - to * 2.0).length() < 0.012, "{p}");
        // from outside the near wall shows its back and is not drawn: it is the far one
        let p = r.hit(Vec3::new(-6.0, 0.0, 0.0), Vec3::X, 0.006, 9.0).unwrap();
        assert!((p.x - 2.0).abs() < 0.001, "{p}");
        // the ceiling cut off, the floor is hit from above
        let p = r.hit(Vec3::new(0.3, 0.2, 5.0), Vec3::NEG_Z, 0.006, 0.8).unwrap();
        assert!((p.z + 1.25).abs() < 0.001, "{p}");
        assert!(r.hit(Vec3::new(9.0, 9.0, 9.0), Vec3::ONE, 0.01, 99.0).is_none());
        // at a slant it is still the point that is looked at, and not the nearest of those about it
        let to = Vec3::new(1.6, 0.0, -1.25);
        assert!((r.hit(Vec3::ZERO, to, 0.01, 9.0).unwrap() - to).length() < 0.012);
    }
}
