//! What two pictures of one flash say together, with nothing but the mount
//! between them (docs/TWO_PHONES.md).
//!
//! **The laser's line** ([`Stereo::line`]). A point of it in a's picture lies
//! on a ray, and that ray is a line in b's picture; where that meets the
//! laser's line there is the same point, and the two rays give its place
//! without the plane of light. How far it is from the calibrated plane is what
//! [`crate::watch`] watches.
//!
//! **Texture** ([`Stereo::depths`]). Corners of a's picture are looked for
//! along such lines of b's between a nearest and a farthest depth: a small
//! piece, warped as b sees it, is slid along the line over the picture halved,
//! the place found is looked for back in a, and then settled in the whole
//! picture to a few hundredths of a pixel, the surface's slant with it. Pieces
//! on the laser's line are left out: it moves with the phones and would say so.
//! The two phones' pictures are never equally bright: pieces are compared less
//! their mean and by their contrast. What a piece is off *across* its line no
//! depth explains, only the mount.
//!
//! Neither knows which way the phones lie: all directions come from the rig.

use easyscanner_track::geom::{Camera, M2, V2};
use easyscanner_track::image::{Grey, Mask, Pyramid, View, corners, down};
use easyscanner_track::mat::{self, median};
use easyscanner_track::tracker::Lit;
use rayon::prelude::*;
use scan_algo::geom::{Intrinsics, Pose, V3, add, cross, dot, mat_t_vec, mat_vec, norm, normalize, scale, sub};

use crate::rig::{A, B, Rig};

/// Threads for the texture.
const THREADS: usize = 2;
/// Rays that meet at less than this, deg, say nothing of the depth; and a line of light that meets the other's ray at less.
const RAYS_DEG: f64 = 4.0;
const MEETS_DEG: f64 = 20.0;
/// Two points of the line farther apart in the picture than so many of its steps have nothing between them: the detector gives
/// every third or fourth of a long line.
const LINE_GAP: f64 = 2.5;
/// A point of the line so far from the plane, mm, is not on it by any fault of the mount: it is another point.
const LINE_FAR: f64 = 25.0;
/// The line's points agree when half of them lie within so much of each other, mm, or of a slope along the line: a plane that
/// tilted, or a phone that did, makes one. So many are tried each way, so steep each, mm in [`TILT_MM`].
const LINE_LOOSE: f64 = 0.5;
const SLOPES: i32 = 12;
const STEEP: f64 = 0.15;
/// … at least so many of them, and this share of those found, within the band that half makes them expect.
const LINE_POINTS: usize = 40;
const LINE_SHARE: f64 = 0.5;
/// The slope of the line in space is taken over so many of its points each way.
const SLOPE: usize = 10;
/// The middle of where a rig scans, mm ahead of it, and the length the plane's tilts are counted by.
pub const AHEAD_MM: f64 = 350.0;
pub const TILT_MM: f64 = 100.0;

/// Half a piece of picture, px, in the halved picture and in the whole one.
const HALF: usize = 5;
const SIDE: usize = 2 * HALF + 1;
const N: usize = SIDE * SIDE;
const WIDE: usize = SIDE + 2;
/// A piece slid along its line is every second row of itself: those between say little more in the halved picture.
const ROWS: usize = HALF + 1;
/// Corners are taken so far from the laser's line, px of the whole picture, …
const STRIPE_RIM: f64 = 22.0;
/// … from squares of the halved picture so large, so many from each, this far apart.
const TILE: usize = 90;
const LEAST_TILE: usize = 8;
const APART: f32 = 9.0;
/// A piece must vary so much, grey levels rms, and none of it be blown out: the LEDs' own glare stands behind what it is on.
const VARIES: f32 = 3.0;
const BLOWN: f32 = 250.0;
/// How alike a piece must be where it is found first and in the end, and how much less any other place along the line.
const ALIKE: f32 = 0.75;
const ALIKE_FINE: f32 = 0.85;
const RIVAL: f32 = 0.9;
/// Looked for back it comes within so much, px of the halved picture.
const BACK: f64 = 1.5;
/// No place is found better than this, px: the lens and what the pieces do between the pixels.
const FLOOR_PX: f64 = 0.05;
/// A depth less sure than this share of itself is none.
const SURE: f64 = 0.02;

/// What the line seen by both says in one flash.
#[derive(Clone, Debug, Default)]
pub struct Line {
    /// So many points were found in both and agree with each other.
    pub points: usize,
    /// How far they are from the calibrated plane, along its normal, mm (median).
    pub off_mm: f64,
    /// … and how far the scan puts them off for that, along the line of sight.
    pub scan_mm: f64,
    /// The nearest and the farthest of them from a, mm.
    pub depths: Option<(f64, f64)>,
    /// It in up to three pieces from one end to the other.
    pub pieces: Vec<LinePiece>,
}

/// A piece of the line: what it is off the plane, and what would make it so.
#[derive(Clone, Debug)]
pub struct LinePiece {
    pub points: usize,
    pub off_mm: f64,
    /// How the offs of its points spread, mm.
    pub spread_mm: f64,
    /// Off times this is how far the scan is off there.
    pub gain: f64,
    /// What the plane shifted by 1 mm would put it off, tilted along the line by 1 mm in [`TILT_MM`], and tilted ahead.
    pub plane: [f64; 3],
    /// What b turned about its lens by 1 rad about each axis of a's, and moved along it by 1 mm, would.
    pub mount: [f64; 6],
}

/// A corner found in both pictures.
#[derive(Clone, Copy, Debug)]
pub struct Depth {
    /// In a's picture.
    pub px: V2,
    /// In a's camera frame, mm.
    pub x: V3,
    /// How far it may be off along a's ray, mm, 1 sigma.
    pub off_mm: f64,
    /// How far in b's picture it is beside the line it should be on, px, …
    pub across_px: f64,
    /// … and what b turned and moved would make that, as in [`LinePiece::mount`].
    pub mount: [f64; 6],
}

impl Depth {
    /// As the tracker takes the laser's points: a place in the picture whose depth is known.
    pub fn lit(&self) -> Lit {
        Lit { px: self.px, x: self.x }
    }
}

/// Where corners are looked for.
#[derive(Clone, Copy, Debug)]
pub struct Search {
    /// Between these depths, mm.
    pub near: f64,
    pub far: f64,
    /// So far beside the line, px: a mount that turned shows only so.
    pub across_px: f64,
    pub most: usize,
}

/// A phone's picture made ready.
pub struct Picture {
    pyr: Pyramid,
    /// Where in the halved picture a piece may lie.
    clear: Mask,
}

impl Picture {
    /// `line`: the points of the laser's line in it.
    fn of(grey: Grey, line: &[[f32; 2]]) -> Picture {
        let pyr = Pyramid::of(grey);
        let mut clear = Mask::new(pyr.0[1].w, pyr.0[1].h, true);
        for p in line.iter().step_by(4) {
            clear.clear_about(down(p.map(f64::from), 1), 0.5 * STRIPE_RIM);
        }
        Picture { pyr, clear }
    }
}

/// The two cameras and the mount.
pub struct Stereo {
    /// `x_a = b_in_a.to_cam(x_b)`.
    b_in_a: Pose,
    /// a's lens in b's frame.
    a_in_b: V3,
    cams: [Camera; 2],
    pool: rayon::ThreadPool,
}

/// A ray of a's as b sees it.
struct Epipolar {
    /// In a's frame, z = 1; in b's.
    ray: V3,
    dir: V3,
    /// Across the plane of the ray and both lenses, of length 1, in b's frame.
    side: V3,
}

impl Stereo {
    /// `k`: each phone's lens as it is for a picture of its size.
    pub fn new(rig: &Rig, k: [&Intrinsics; 2]) -> Result<Stereo, String> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(THREADS).thread_name(|i| format!("stereo-{i}")).build().map_err(|e| format!("stereo: {e}"))?;
        let b_in_a = *rig.b_in_a();
        Ok(Stereo { b_in_a, a_in_b: b_in_a.to_board([0.0; 3]), cams: k.map(|k| Camera::new(k, k.width as usize, k.height as usize)), pool })
    }

    fn epipolar(&self, a: V2) -> Option<Epipolar> {
        let [x, y] = self.cams[A].ray(a);
        let ray = [x, y, 1.0];
        let dir = mat_t_vec(&self.b_in_a.r, ray);
        Some(Epipolar { ray, dir, side: normalize(cross(self.a_in_b, dir))? })
    }

    /// The depth (a's z, mm) at which a's ray passes nearest to b's ray `q`; `None` where they hardly meet or behind a camera.
    fn depth(&self, e: &Epipolar, q: V3) -> Option<f64> {
        let across = cross(q, e.dir);
        let l2 = dot(across, across);
        if l2 < (dot(q, q) * dot(e.dir, e.dir)) * RAYS_DEG.to_radians().sin().powi(2) {
            return None;
        }
        let z = -dot(cross(q, self.a_in_b), across) / l2;
        (z > 1.0 && add(self.a_in_b, scale(e.dir, z))[2] > 1.0).then_some(z)
    }

    /// What b turned and moved does to something at `x` (a's frame), along `m`: by how much b's rays pass it by.
    fn passes(&self, x: V3, m: V3) -> [f64; 6] {
        let t = cross(sub(x, self.b_in_a.t), m);
        [t[0], t[1], t[2], m[0], m[1], m[2]]
    }

    /// The laser's line found in both pictures, against the plane it should be on (a's frame).
    pub fn line(&self, a: &[[f32; 2]], b: &[[f32; 2]], (n, d): (V3, f64)) -> Line {
        let (a, b) = (in_order(a), in_order(b));
        let q: Vec<V3> = b.iter().map(|p| self.cams[B].ray(*p)).map(|[x, y]| [x, y, 1.0]).collect();
        // the plane's own directions: ahead of the phones, and along the line
        let ahead = add([0.0, 0.0, 1.0], [self.b_in_a.r[0][2], self.b_in_a.r[1][2], self.b_in_a.r[2][2]]);
        let Some(ahead) = normalize(sub(ahead, scale(n, dot(n, ahead)))) else { return Line::default() };
        let along = cross(n, ahead);
        let apart = |i: usize| (b[i][0] - b[i - 1][0]).hypot(b[i][1] - b[i - 1][1]);
        let gap = LINE_GAP * median(&mut (1..b.len()).map(apart).collect::<Vec<_>>());
        let mut s = vec![0.0; q.len()];
        // where each is by the rays alone, where the plane has it, and how far that is off
        let mut met: Vec<(V3, V3, f64)> = Vec::with_capacity(a.len());
        for p in &a {
            let Some(e) = self.epipolar(*p) else { continue };
            let z0 = d / dot(n, e.ray);
            if !(z0 > 1.0 && z0 < 1e5) {
                continue;
            }
            s.iter_mut().zip(&q).for_each(|(s, q)| *s = dot(e.side, *q));
            let mut best: Option<(V3, f64)> = None;
            for i in 1..s.len() {
                if (s[i] > 0.0) == (s[i - 1] > 0.0) || apart(i) > gap {
                    continue;
                }
                let step = sub(q[i], q[i - 1]);
                if (s[i] - s[i - 1]).abs() < MEETS_DEG.to_radians().sin() * norm(step) {
                    continue;
                }
                let Some(z) = self.depth(&e, add(q[i - 1], scale(step, s[i - 1] / (s[i - 1] - s[i])))) else { continue };
                let x = scale(e.ray, z);
                let off = dot(n, x) - d;
                if best.is_none_or(|b| off.abs() < b.1.abs()) {
                    best = Some((x, off));
                }
            }
            if let Some((x, off)) = best.filter(|b| b.1.abs() < LINE_FAR) {
                met.push((x, scale(e.ray, z0), off));
            }
        }
        let half = met.len() / 2;
        if half < LINE_POINTS / 2 {
            return Line::default();
        }
        // the narrowest band half of them lie in: what the other's shade puts elsewhere does not count
        let far = |m: &(V3, V3, f64), slope: f64| m.2 - slope * dot(along, m.0) / TILT_MM;
        let mut offs = vec![0.0; met.len()];
        let mut band = |slope: f64| {
            offs.iter_mut().zip(&met).for_each(|(o, m)| *o = far(m, slope));
            offs.sort_unstable_by(f64::total_cmp);
            let (wide, at) = (0..offs.len() - half).map(|i| (offs[i + half] - offs[i], i)).min_by(|x, y| x.0.total_cmp(&y.0)).expect("some");
            (wide, 0.5 * (offs[at] + offs[at + half]), slope)
        };
        let (wide, mid, slope) = (-SLOPES..=SLOPES).map(|i| band(STEEP * i as f64)).min_by(|x, y| x.0.total_cmp(&y.0)).expect("some");
        let reach = (2.2 * wide).max(0.1);
        let good: Vec<usize> = (0..met.len()).filter(|&i| (far(&met[i], slope) - mid).abs() < reach).collect();
        if wide > LINE_LOOSE || good.len() < LINE_POINTS || (good.len() as f64) < LINE_SHARE * met.len() as f64 {
            return Line::default();
        }
        let gain = |x: V3| {
            // a's point is off along its own ray, b's along b's
            let of = |ray: V3| norm(ray) / dot(n, ray).abs().max(1e-6);
            (0.5 * (of(x).powi(2) + of(sub(x, self.b_in_a.t)).powi(2))).sqrt()
        };
        let mount = |i: usize| {
            let (lo, hi) = (i.saturating_sub(SLOPE), (i + SLOPE).min(met.len() - 1));
            let way = sub(met[hi].1, met[lo].1);
            let tangent = normalize(way).filter(|_| norm(way) < 60.0).unwrap_or(along);
            let x = met[i].0;
            // b's rays through the line make a sheet, and a's ray meets that
            let sheet = cross(sub(x, self.b_in_a.t), tangent);
            let k = -dot(n, x) / dot(sheet, x);
            self.passes(x, sheet).map(|v| v * k)
        };
        let mut pieces = Vec::new();
        for of in good.chunks(good.len().div_ceil(3).max(LINE_POINTS / 2)) {
            let mut o: Vec<f64> = of.iter().map(|&i| met[i].2).collect();
            let off_mm = median(&mut o);
            let mut away: Vec<f64> = o.iter().map(|v| (v - off_mm).abs()).collect();
            let mut p = LinePiece { points: of.len(), off_mm, spread_mm: 1.48 * median(&mut away), gain: 0.0, plane: [0.0; 3], mount: [0.0; 6] };
            let share = 1.0 / of.len() as f64;
            for &i in of {
                let x = met[i].0;
                p.gain += share * gain(x);
                let row = [1.0, dot(along, x) / TILT_MM, (dot(ahead, x) - AHEAD_MM) / TILT_MM];
                p.plane.iter_mut().zip(row).for_each(|(o, v)| *o += share * v);
                p.mount.iter_mut().zip(mount(i)).for_each(|(o, v)| *o += share * v);
            }
            pieces.push(p);
        }
        let off_mm = median(&mut good.iter().map(|&i| met[i].2).collect::<Vec<_>>());
        let scan_mm = off_mm * median(&mut good.iter().map(|&i| gain(met[i].0)).collect::<Vec<_>>());
        let deep = good.iter().map(|&i| met[i].0[2]).fold((f64::INFINITY, 0.0f64), |d, z| (d.0.min(z), d.1.max(z)));
        Line { points: good.len(), off_mm, scan_mm, depths: Some(deep), pieces }
    }

    /// The two pictures of a flash made ready, each with the points of the laser's line in it.
    pub fn ready(&self, a: (Grey, &[[f32; 2]]), b: (Grey, &[[f32; 2]])) -> [Picture; 2] {
        let (a, b) = self.pool.install(|| rayon::join(|| Picture::of(a.0, a.1), || Picture::of(b.0, b.1)));
        [a, b]
    }

    /// Corners of a's picture found in b's, with their places in space.
    pub fn depths(&self, a: &Picture, b: &Picture, o: &Search) -> Vec<Depth> {
        // a piece, and it warped into the other's view, stays inside
        let rim = 2 * HALF;
        if [a, b].iter().any(|p| p.pyr.0[1].w.min(p.pyr.0[1].h) <= 2 * rim + LEAST_TILE) {
            return Vec::new();
        }
        self.pool.install(|| {
            let g = &a.pyr.0[1];
            let (nx, ny) = ((g.w - 2 * rim).div_ceil(TILE), (g.h - 2 * rim).div_ceil(TILE));
            let each = o.most.div_ceil(nx * ny).max(1);
            let tiles: Vec<[usize; 4]> = (0..nx * ny)
                .map(|i| {
                    let (x, y) = (rim + i % nx * TILE, rim + i / nx * TILE);
                    [x, y, TILE.min(g.w - rim - x), TILE.min(g.h - rim - y)]
                })
                .filter(|t| t[2] > LEAST_TILE && t[3] > LEAST_TILE)
                .collect();
            let found: Vec<V2> = tiles.par_iter().flat_map_iter(|t| corners(g, &a.clear, *t, each, APART)).collect();
            found.par_iter().with_min_len(8).filter_map(|p| self.find(a, b, p.map(|v| 2.0 * v + 0.5), o)).collect()
        })
    }

    /// The corner at `p` of a's whole picture.
    fn find(&self, a: &Picture, b: &Picture, p: V2, o: &Search) -> Option<Depth> {
        let reach = if o.across_px <= 1.0 { 0 } else { (0.5 * o.across_px).ceil() as usize };
        let there = self.along(A, p, a, b, o, reach)?;
        // the same way back
        let back = self.along(B, there.0, b, a, o, reach)?;
        if (back.0[0] - p[0]).hypot(back.0[1] - p[1]) > 2.0 * BACK {
            return None;
        }
        let warp = self.warp(A, p, there.1)?;
        let e = self.epipolar(p)?;
        // the way the place moves in b's picture as the depth does
        let (near, far) = (self.seen(A, e.ray, 0.98 * there.1)?, self.seen(A, e.ray, 1.02 * there.1)?);
        let way = [near[0] - far[0], near[1] - far[1]];
        let l = way[0].hypot(way[1]);
        let (q, off_px) = settle(&a.pyr.0[0], &b.pyr.0[0], p, &warp, there.0, way.map(|v| v / l))?;
        // a pixel on along the line is so much deeper
        let (d, next) = (self.met(p, q)?, self.met(p, [q[0] + way[0] / l, q[1] + way[1] / l])?);
        let d = Depth { off_mm: norm(sub(next.x, d.x)) * off_px, ..d };
        let z = d.x[2];
        ((o.near..=o.far).contains(&z) && d.off_mm < SURE * z && d.across_px.abs() <= o.across_px + 1.0).then_some(d)
    }

    /// What is seen at `p` by a and at `q` by b.
    pub(crate) fn met(&self, p: V2, q: V2) -> Option<Depth> {
        let e = self.epipolar(p)?;
        let [x, y] = self.cams[B].ray(q);
        let r = [x, y, 1.0];
        let x = scale(e.ray, self.depth(&e, r)?);
        // how far b's ray is beside the plane of the two lenses, where it meets the picture
        let k = self.cams[B].f() / e.side[0].hypot(e.side[1]).max(1e-6);
        let mount = self.passes(x, mat_vec(&self.b_in_a.r, e.side)).map(|v| -v * k / self.b_in_a.to_board(x)[2]);
        Some(Depth { px: p, x, off_mm: f64::NAN, across_px: k * dot(e.side, r), mount })
    }

    /// Where a point `z` deep on `eye`'s ray is seen by the other, px of its whole picture.
    fn seen(&self, eye: usize, ray: V3, z: f64) -> Option<V2> {
        let x = scale(ray, z);
        let (x, cam) = if eye == A { (self.b_in_a.to_board(x), &self.cams[B]) } else { (self.b_in_a.to_cam(x), &self.cams[A]) };
        let q = cam.pixel(x);
        (q[0] > -1e5).then_some(q)
    }

    /// How a small piece about `p` of `eye`'s picture, `z` deep and facing both cameras alike, is mapped into the other's.
    fn warp(&self, eye: usize, p: V2, z: f64) -> Option<M2> {
        let ray = |p: V2| {
            let [x, y] = self.cams[eye].ray(p);
            [x, y, 1.0]
        };
        let x = scale(ray(p), z);
        let other = if eye == A { self.b_in_a.t } else { self.a_in_b };
        let n = add(normalize(x)?, normalize(sub(x, other))?);
        let of = |p: V2| {
            let r = ray(p);
            self.seen(eye, r, dot(n, x) / dot(n, r))
        };
        const STEP: f64 = 4.0;
        let (l, r, u, d) = (of([p[0] - STEP, p[1]])?, of([p[0] + STEP, p[1]])?, of([p[0], p[1] - STEP])?, of([p[0], p[1] + STEP])?);
        let m = [0, 1].map(|i| [(r[i] - l[i]) / (2.0 * STEP), (d[i] - u[i]) / (2.0 * STEP)]);
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        (0.2..5.0).contains(&det).then_some(m)
    }

    /// Slides the piece about `p` of `eye`'s picture along its line in the other's: where it is most alike, px of the whole picture,
    /// and how deep that is by `eye`.
    fn along(&self, eye: usize, p: V2, from: &Picture, to: &Picture, o: &Search, reach: usize) -> Option<(V2, f64)> {
        let g = &to.pyr.0[1];
        let [x, y] = self.cams[eye].ray(p);
        let ray = [x, y, 1.0];
        // the line by the inverse depth, which it runs evenly by
        const KNOTS: usize = 17;
        let (r0, r1) = (1.0 / o.far, 1.0 / o.near);
        let inside = |q: &V2| q[0] >= HALF as f64 && q[1] >= HALF as f64 && q[0] < (g.w - HALF) as f64 && q[1] < (g.h - HALF) as f64;
        let mut line: Vec<(V2, f64)> = Vec::with_capacity(1024);
        let mut last: Option<(V2, f64)> = None;
        let mut carry = 0.0;
        for i in 0..KNOTS {
            let rho = r0 + (r1 - r0) * i as f64 / (KNOTS - 1) as f64;
            let now = self.seen(eye, ray, 1.0 / rho).map(|q| (down(q, 1), rho));
            if let (Some((a, ra)), Some((b, rb))) = (last, now) {
                let l = (b[0] - a[0]).hypot(b[1] - a[1]);
                let mut at = carry;
                while at < l {
                    let f = at / l;
                    let q = [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])];
                    if inside(&q) {
                        line.push((q, ra + f * (rb - ra)));
                    }
                    at += 1.0;
                }
                carry = at - l;
            }
            last = now;
        }
        let n = line.len();
        if n < 3 {
            return None;
        }
        let (first, end) = (line[0].0, line[n - 1].0);
        let l = (end[0] - first[0]).hypot(end[1] - first[1]);
        if l < 1.0 {
            return None;
        }
        let way = [(end[0] - first[0]) / l, (end[1] - first[1]) / l];
        let side = [-way[1], way[0]];
        let warp = self.warp(eye, p, 1.0 / line[n / 2].1).or_else(|| self.warp(eye, p, 1.0 / line[n / 4].1))?;
        let back = mat::inv(&warp);
        let into = |v: V2| [back[0][0] * v[0] + back[0][1] * v[1], back[1][0] * v[0] + back[1][1] * v[1]];
        // the piece, its rows along the line
        let mut t: [f32; N] = grab(from.pyr.0[1].view(), down(p, 1), into(way), into(side), SIDE);
        if t.iter().any(|v| *v >= BLOWN) {
            return None;
        }
        // its mean and size are those of the rows that are slid
        let slid = |t: &[f32; N], f: &dyn Fn(f32) -> f32| t.as_chunks::<SIDE>().0.iter().step_by(2).flatten().map(|v| f(*v)).sum::<f32>();
        let mean = slid(&t, &|v| v) / (ROWS * SIDE) as f32;
        t.iter_mut().for_each(|v| *v -= mean);
        let size = slid(&t, &|v| v * v).sqrt();
        if size < VARIES * ((ROWS * SIDE) as f32).sqrt() {
            return None;
        }
        // the other's picture along the line, as wide as is looked: the nearest pixels, for this only says about where it is
        let (rows, cols) = (SIDE + 2 * reach, n + 2 * HALF);
        let at: Vec<[f32; 2]> = (0..cols)
            .map(|k| {
                // on past its ends
                let k = k as f64 - HALF as f64;
                let i = (k.max(0.0) as usize).min(n - 1);
                [0, 1].map(|a| (line[i].0[a] + (k - i as f64) * way[a]) as f32 + 0.5)
            })
            .collect();
        let mut px = vec![0f32; rows * cols];
        let most = [g.w as i32 - 1, g.h as i32 - 1];
        for (j, row) in px.chunks_exact_mut(cols).enumerate().filter(|(j, _)| reach > 0 || j % 2 == 0) {
            let d = j as f32 - (HALF + reach) as f32;
            let d = side.map(|s| d * s as f32);
            for (v, q) in row.iter_mut().zip(&at) {
                let (x, y) = (((q[0] + d[0]) as i32).clamp(0, most[0]), ((q[1] + d[1]) as i32).clamp(0, most[1]));
                *v = g.px[y as usize * g.w + x as usize] as f32;
            }
        }
        let mut alike = vec![0f32; n * (2 * reach + 1)];
        let (mut sum, mut sq, mut by) = (vec![0f32; cols], vec![0f32; cols], vec![0f32; n]);
        for (shift, out) in alike.chunks_exact_mut(n).enumerate() {
            sum.fill(0.0);
            sq.fill(0.0);
            by.fill(0.0);
            for (j, line) in t.as_chunks::<SIDE>().0.iter().enumerate().step_by(2) {
                let row = &px[(j + shift) * cols..][..cols];
                for ((s, q), v) in sum.iter_mut().zip(&mut sq).zip(row) {
                    *s += v;
                    *q += v * v;
                }
                for (i, v) in line.iter().enumerate() {
                    by.iter_mut().zip(&row[i..]).for_each(|(o, p)| *o += v * p);
                }
            }
            // the sums of the piece at each step, from those of the one before; whole numbers, so nothing is lost
            let first = |v: &[f32]| v[..SIDE].iter().map(|v| *v as f64).sum::<f64>();
            let (mut s, mut q) = (first(&sum), first(&sq));
            for (k, o) in out.iter_mut().enumerate() {
                let vary = (q - s * s / (ROWS * SIDE) as f64).max(0.0).sqrt() as f32;
                *o = if vary > SIDE as f32 { by[k] / (vary * size) } else { 0.0 };
                if k + 1 < n {
                    s += (sum[k + SIDE] - sum[k]) as f64;
                    q += (sq[k + SIDE] - sq[k]) as f64;
                }
            }
        }
        let best = (0..alike.len()).max_by(|&i, &j| alike[i].total_cmp(&alike[j]))?;
        let (k, top) = (best % n, alike[best]);
        let rival = alike.iter().enumerate().filter(|(i, _)| (i % n).abs_diff(k) > HALF).map(|(_, v)| *v).fold(0.0, f32::max);
        if top < ALIKE || rival > RIVAL * top {
            return None;
        }
        // between the steps, by the two beside it
        let row = &alike[best / n * n..][..n];
        let d = if k > 0 && k + 1 < n {
            let (a, c) = (row[k - 1] as f64, row[k + 1] as f64);
            (0.5 * (a - c) / (a + c - 2.0 * top as f64).min(-1e-6)).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let beside = (best / n) as f64 - reach as f64;
        let q = [0, 1].map(|i| line[k].0[i] + d * way[i] + beside * side[i]);
        to.clear.near(q).then(|| (q.map(|v| 2.0 * v + 0.5), 1.0 / line[k].1))
    }
}

/// `SIDE` or [`WIDE`] samples each way about `at`, by steps of `dx` along a row and `dy` from row to row.
fn grab<const K: usize>(g: View, at: V2, dx: V2, dy: V2, side: usize) -> [f32; K] {
    let mut out = [0f32; K];
    let m = 0.5 * (side - 1) as f64;
    let reach = [0, 1].map(|i| m * (dx[i].abs() + dy[i].abs()));
    let inside = at[0] - reach[0] >= 0.0 && at[1] - reach[1] >= 0.0 && at[0] + reach[0] < g.w as f64 - 1.001 && at[1] + reach[1] < g.h as f64 - 1.001;
    for (j, row) in out.chunks_exact_mut(side).enumerate() {
        let j = j as f64 - m;
        for (i, o) in row.iter_mut().enumerate() {
            let i = i as f64 - m;
            let (x, y) = ((at[0] + i * dx[0] + j * dy[0]) as f32, (at[1] + i * dx[1] + j * dy[1]) as f32);
            *o = if inside { g.inside(x, y) } else { g.at(x, y) };
        }
    }
    out
}

/// Takes the mean off; what is left, the root of the sum of squares.
fn less_mean(v: &mut [f32; N]) -> f32 {
    let m = v.iter().sum::<f32>() / N as f32;
    v.iter_mut().for_each(|x| *x -= m);
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// The piece about `p` of `a`, mapped by `warp`, found in `b` from `q` on in the whole pictures: where, and how well that is known
/// along `way`, px. The piece may also be drawn out along `way`, more and more to one side: a surface that faces one camera more
/// than the other is.
fn settle(a: &Grey, b: &Grey, p: V2, warp: &M2, q: V2, way: V2) -> Option<(V2, f64)> {
    let back = mat::inv(warp);
    let wide: [f32; WIDE * WIDE] = grab(a.view(), p, [back[0][0], back[1][0]], [back[0][1], back[1][1]], WIDE);
    let (mut t, mut j) = ([0f32; N], [[0f32; N]; 4]);
    let coord = |i: usize| i as f32 - HALF as f32;
    let w = way.map(|v| v as f32);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let (k, c) = (y * SIDE + x, (y + 1) * WIDE + x + 1);
            let (gx, gy) = (0.5 * (wide[c + 1] - wide[c - 1]), 0.5 * (wide[c + WIDE] - wide[c - WIDE]));
            let g = w[0] * gx + w[1] * gy;
            t[k] = wide[c];
            (j[0][k], j[1][k], j[2][k], j[3][k]) = (gx, gy, coord(x) * g, coord(y) * g);
        }
    }
    let size = less_mean(&mut t);
    if size < VARIES * SIDE as f32 {
        return None;
    }
    for c in &mut j {
        less_mean(c);
    }
    let mut h: mat::M<4, 4> = std::array::from_fn(|r| std::array::from_fn(|c| j[r].iter().zip(&j[c]).map(|(x, y)| x * y).sum::<f32>() as f64));
    // drawn out by a third and more is not likely
    (h[2][2], h[3][3]) = (h[2][2] + 200.0, h[3][3] + 200.0);
    let inv = mat::solve(&h, &mat::eye())?;
    let (mut at, mut out) = (q, [0.0f64; 2]);
    let look = |at: V2, out: [f64; 2]| {
        let mut s: [f32; N] = grab(b.view(), at, [1.0 + way[0] * out[0], way[1] * out[0]], [way[0] * out[1], 1.0 + way[1] * out[1]], SIDE);
        let n = less_mean(&mut s);
        (s, n)
    };
    for _ in 0..8 {
        let (s, n) = look(at, out);
        let k = size / n.max(1e-3);
        let g: [f64; 4] = std::array::from_fn(|r| j[r].iter().zip(s.iter().zip(&t)).map(|(j, (s, t))| j * (s * k - t)).sum::<f32>() as f64);
        let d = mat::vec_mul(&inv, &g);
        at = [at[0] - d[0], at[1] - d[1]];
        out = [out[0] - d[2], out[1] - d[3]].map(|v| v.clamp(-0.6, 0.6));
        if (at[0] - q[0]).hypot(at[1] - q[1]) > HALF as f64 || !(at[0] + at[1]).is_finite() {
            return None;
        }
        if d[0].hypot(d[1]) < 0.01 {
            break;
        }
    }
    let (s, n) = look(at, out);
    let alike = s.iter().zip(&t).map(|(x, y)| x * y).sum::<f32>() / (n * size).max(1e-3);
    if alike < ALIKE_FINE {
        return None;
    }
    // what is left unlike, as noise
    let k = size / n;
    let left = s.iter().zip(&t).map(|(s, t)| (s * k - t).powi(2)).sum::<f32>() as f64 / (N - 6) as f64;
    let var = way[0] * (inv[0][0] * way[0] + inv[0][1] * way[1]) + way[1] * (inv[1][0] * way[0] + inv[1][1] * way[1]);
    Some((at, (left * var).sqrt().hypot(FLOOR_PX)))
}

/// The laser's points in the order they lie along its line: one for each row or each column of the picture, as they were found.
fn in_order(px: &[[f32; 2]]) -> Vec<V2> {
    let whole = |a: usize| px.iter().filter(|p| p[a].fract() == 0.0).count();
    let by = usize::from(whole(1) > whole(0));
    let mut v: Vec<V2> = px.iter().map(|p| p.map(f64::from)).collect();
    v.sort_by(|a, b| a[by].total_cmp(&b[by]));
    v
}

#[cfg(test)]
#[path = "stereo_tests.rs"]
mod tests;
