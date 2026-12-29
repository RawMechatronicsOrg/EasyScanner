//! Finding small pieces of an earlier picture in a new one, near where they
//! are expected.
//!
//! Each point keeps a few pictures it was seen in, from different sides. Its
//! piece in one of them is warped as the expected pose sees it, then slid
//! over the new picture (inverse compositional Lucas-Kanade, coarse to fine,
//! brightness and contrast free). Always against such a kept picture, never
//! the previous frame's: small errors do not add up.

use std::sync::Arc;

use rayon::prelude::*;

use crate::geom::{M2, V2};
use crate::image::{Crop, LEVELS, Mask, Pyramid, View, down, mirrored};
use crate::mat;

pub const HALF: usize = 5;
pub const SIDE: usize = 2 * HALF + 1;
const N: usize = SIDE * SIDE;
/// With the rim its slopes need.
const WIDE: usize = SIDE + 2;
/// A piece whose brightness varies less than this in all has nothing to be found by.
const PLAIN: f32 = SIDE as f32 * 1.5;

/// A piece of a kept picture: what is about it there, where it is, and how the view to be searched maps that picture's pixels.
#[derive(Clone)]
pub struct Piece {
    pub of: Arc<Crop>,
    pub uv: V2,
    pub warp: M2,
}

/// The piece as the view to be searched sees it, less its mean, and its slopes less theirs.
struct Template {
    t: [f32; N],
    gx: [f32; N],
    gy: [f32; N],
    size: f32,
}

fn less_mean(v: &mut [f32; N]) {
    let m = v.iter().sum::<f32>() / N as f32;
    v.iter_mut().for_each(|x| *x -= m);
}

fn size(v: &[f32; N]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// `n` x `n` samples of `g` from `at` on, by steps of `dx` across and `dy` down.
#[inline]
fn sample<const K: usize>(g: View, at: [f32; 2], dx: [f32; 2], dy: [f32; 2], n: usize) -> [f32; K] {
    let mut out = [0f32; K];
    let m = (n - 1) as f32;
    let far = |a: f32, x: f32, y: f32| [a, a + m * x, a + m * y, a + m * (x + y)];
    let (xs, ys) = (far(at[0], dx[0], dy[0]), far(at[1], dx[1], dy[1]));
    let within = |v: [f32; 4], n: usize| v.iter().all(|x| *x >= 0.0 && *x < n as f32 - 1.001);
    let inside = within(xs, g.w) && within(ys, g.h);
    for (j, row) in out.chunks_exact_mut(n).enumerate() {
        let (x, y) = (at[0] + j as f32 * dy[0], at[1] + j as f32 * dy[1]);
        for (i, o) in row.iter_mut().enumerate() {
            let (u, v) = (x + i as f32 * dx[0], y + i as f32 * dx[1]);
            *o = if inside { g.inside(u, v) } else { g.at(u, v) };
        }
    }
    out
}

fn template(p: &Piece, level: usize) -> Template {
    let b = mat::inv(&p.warp).map(|r| r.map(|v| v as f32));
    let (g, c) = p.of.view(level, down(p.uv, level));
    let c = c.map(|v| v as f32);
    let (dx, dy) = ([b[0][0], b[1][0]], [b[0][1], b[1][1]]);
    let r = (HALF + 1) as f32;
    let at = [c[0] - r * (dx[0] + dy[0]), c[1] - r * (dx[1] + dy[1])];
    let wide: [f32; WIDE * WIDE] = sample(g, at, dx, dy, WIDE);
    let mut o = Template { t: [0.0; N], gx: [0.0; N], gy: [0.0; N], size: 0.0 };
    for j in 0..SIDE {
        for i in 0..SIDE {
            let (k, q) = (j * SIDE + i, (j + 1) * WIDE + i + 1);
            o.t[k] = wide[q];
            o.gx[k] = 0.5 * (wide[q + 1] - wide[q - 1]);
            o.gy[k] = 0.5 * (wide[q + WIDE] - wide[q - WIDE]);
        }
    }
    less_mean(&mut o.t);
    less_mean(&mut o.gx);
    less_mean(&mut o.gy);
    o.size = size(&o.t);
    o
}

/// What a piece as steep as that tells of its place, 1/px2. A corner is found to a quarter of a pixel; an edge as well
/// across, but along it by a pixel or worse: it slides. Measured on the strobed film of 2026-12-27 (0.24 px where the
/// slopes' sum is over 10000, 0.6 at 650, 1.2 at 50).
pub fn information(steep: &M2) -> M2 {
    let (l, v) = mat::eigen2(steep);
    let k = l.map(|l| 1.0 / (0.0625 + 250.0 / (l.max(0.0) + 100.0)));
    std::array::from_fn(|i| std::array::from_fn(|j| (0..2).map(|e| k[e] * v[e][i] * v[e][j]).sum()))
}

#[derive(Clone, Copy, Debug)]
pub struct Aligned {
    pub uv: V2,
    /// -1..1.
    pub alike: f64,
    /// The sums of its slopes' products.
    pub steep: M2,
}

/// Where the piece is found from `uv` on.
pub fn align(p: &Piece, pyr: &Pyramid, uv: V2) -> Aligned {
    let mut o = Aligned { uv, alike: -1.0, steep: [[0.0; 2]; 2] };
    for level in (0..LEVELS).rev() {
        let (t, g) = (template(p, level), pyr.0[level].view());
        let (mut a, mut b, mut c) = (1e-3f32, 0f32, 1e-3f32);
        for (x, y) in t.gx.iter().zip(&t.gy) {
            a += x * x;
            b += x * y;
            c += y * y;
        }
        let det = a * c - b * b;
        let q = down(o.uv, level);
        let mut q = [q[0] as f32, q[1] as f32];
        let look = |q: [f32; 2]| {
            let mut s: [f32; N] = sample(g, [q[0] - HALF as f32, q[1] - HALF as f32], [1.0, 0.0], [0.0, 1.0], SIDE);
            less_mean(&mut s);
            let n = size(&s);
            (s, n)
        };
        let seen = t.size > PLAIN;
        if seen {
            for _ in 0..8 {
                // a wild start: nothing to be found there
                if !(q[0].abs() < 1e5 && q[1].abs() < 1e5) {
                    break;
                }
                let (s, n) = look(q);
                let k = t.size / n.max(1e-3);
                let (mut gx, mut gy) = (0f32, 0f32);
                for i in 0..N {
                    let e = s[i] * k - t.t[i];
                    gx += t.gx[i] * e;
                    gy += t.gy[i] * e;
                }
                let d = [(c * gx - b * gy) / det, (a * gy - b * gx) / det];
                // a step longer than the piece is a guess
                let far = d[0].hypot(d[1]);
                let short = (HALF as f32 / far.max(1e-6)).min(1.0);
                q = [q[0] - d[0] * short, q[1] - d[1] * short];
                if far < 0.01 {
                    break;
                }
            }
        }
        let s = (1u32 << level) as f64;
        o.uv = [(q[0] as f64 + 0.5) * s - 0.5, (q[1] as f64 + 0.5) * s - 0.5];
        if level == 0 {
            o.steep = [[a as f64, b as f64], [b as f64, c as f64]];
            if seen && q[0].abs() < 1e5 && q[1].abs() < 1e5 {
                let (s, n) = look(q);
                o.alike = (s.iter().zip(&t.t).map(|(x, y)| x * y).sum::<f32>() / (n * t.size).max(1e-3)) as f64;
            }
        }
    }
    o
}

/// How alike a piece is to the picture at every whole pixel up to `reach` about a place, at one level of the pyramid.
pub struct Map {
    /// By rows, `2 reach + 1` each way.
    pub alike: Vec<f32>,
    /// The place less the middle of the map.
    pub off: V2,
}

/// Nothing where `clear` is not, or outside the picture; the place itself may be there.
pub fn slide(p: &Piece, pyr: &Pyramid, uv: V2, level: usize, reach: usize, clear: &Mask) -> Map {
    let side = 2 * reach + 1;
    let g = &pyr.0[level];
    let c = down(uv, level);
    let mid = [c[0].round(), c[1].round()];
    let mut o = Map { alike: vec![0.0; side * side], off: [c[0] - mid[0], c[1] - mid[1]] };
    let t = template(p, level);
    if t.size <= PLAIN {
        return o;
    }
    let (x0, y0) = (mid[0] as isize - reach as isize, mid[1] as isize - reach as isize);
    let free = |i: usize, j: usize| {
        let (x, y) = (x0 + i as isize, y0 + j as isize);
        x >= 0 && y >= 0 && (x as usize) < g.w && (y as usize) < g.h && clear.at(x << level, y << level)
    };
    // the picture about it, and the sums of it and of its squares over every row's piece
    let big = side + 2 * HALF;
    let xs: Vec<usize> = (0..big).map(|i| mirrored(x0 - HALF as isize + i as isize, g.w)).collect();
    let mut px = vec![0f32; big * big];
    let mut sums = vec![[0f32; 2]; side * big];
    for j in 0..big {
        let row = g.row(mirrored(y0 - HALF as isize + j as isize, g.h));
        let out = &mut px[j * big..][..big];
        out.iter_mut().zip(&xs).for_each(|(o, x)| *o = row[*x] as f32);
        for (s, w) in sums[j * side..][..side].iter_mut().zip(out.windows(SIDE)) {
            *s = w.iter().fold([0.0, 0.0], |s, v| [s[0] + v, s[1] + v * v]);
        }
    }
    let mut row = vec![0f32; side];
    for j in 0..side {
        row.fill(0.0);
        for (k, line) in t.t.as_chunks::<SIDE>().0.iter().enumerate() {
            let from = &px[(j + k) * big..][..big];
            for (i, v) in line.iter().enumerate() {
                row.iter_mut().zip(&from[i..]).for_each(|(o, p)| *o += v * p);
            }
        }
        for i in 0..side {
            if !free(i, j) {
                continue;
            }
            let (mut s, mut q) = (0f32, 0f32);
            for k in 0..SIDE {
                let a = sums[(j + k) * side + i];
                s += a[0];
                q += a[1];
            }
            let vary = (q - s * s / N as f32).max(0.0).sqrt();
            // a plain place is like nothing
            if vary > 1.0 {
                o.alike[j * side + i] = (row[i] / (vary * t.size)).clamp(-1.0, 1.0);
            }
        }
    }
    o
}

/// `f` of each of `v`, in their order, by as many as there are.
pub fn each<T: Sync, U: Send>(v: &[T], f: impl Fn(&T) -> U + Sync + Send) -> Vec<U> {
    v.par_iter().with_min_len(16).map(f).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Grey;
    use crate::mat::median;
    use crate::rng::Rng;

    /// A smooth field that can be asked between pixels.
    fn field(seed: u64) -> impl Fn(f64, f64) -> f64 {
        let mut r = Rng(seed);
        let waves: Vec<[f64; 4]> = (0..60).map(|_| [r.within(-0.6, 0.6), r.within(-0.6, 0.6), r.within(-3.0, 3.0), r.within(4.0, 14.0)]).collect();
        move |x, y| 120.0 + waves.iter().map(|w| w[3] * (w[0] * x + w[1] * y + w[2]).sin()).sum::<f64>() * 0.6
    }

    fn picture(w: usize, h: usize, f: impl Fn(f64, f64) -> f64) -> Pyramid {
        let px = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| f(x as f64, y as f64).round().clamp(0.0, 255.0) as u8).collect();
        Pyramid::of(Grey { w, h, px })
    }

    fn piece(p: &Pyramid, uv: V2, warp: M2) -> Piece {
        Piece { of: Arc::new(Crop::of(p, uv)), uv, warp }
    }

    #[test]
    fn a_piece_is_found_where_it_moved_to_under_other_light() {
        let f = field(1);
        let (a, b) = (picture(600, 500, &f), picture(600, 500, |x, y| 0.7 * f(x - 5.3, y + 3.7) + 30.0));
        let mut r = Rng(3);
        let (mut e, mut alike) = (Vec::new(), Vec::new());
        for _ in 0..80 {
            let uv = [r.within(60.0, 540.0), r.within(60.0, 440.0)];
            let g = align(&piece(&a, uv, mat::eye()), &b, uv);
            e.push([g.uv[0] - uv[0] - 5.3, g.uv[1] - uv[1] + 3.7]);
            alike.push(g.alike);
        }
        for k in 0..2 {
            let mean = e.iter().map(|v| v[k]).sum::<f64>() / 80.0;
            let spread = (e.iter().map(|v| (v[k] - mean).powi(2)).sum::<f64>() / 80.0).sqrt();
            assert!(mean.abs() < 0.01 && spread < 0.03, "{mean} {spread}");
        }
        assert!(median(&mut alike) > 0.98);
        // near the edge and far outside nothing goes wrong
        for uv in [[1.0, 2.0], [599.0, 499.0], [-900.0, 1e7], [f64::NAN, 0.0]] {
            align(&piece(&a, [30.0, 30.0], mat::eye()), &b, uv);
        }
    }

    #[test]
    fn a_warped_piece_is_found_by_its_warp() {
        let f = field(4);
        // the new view: turned by 20 degrees and 1.3 times as large about the middle
        let (s, c) = 20f64.to_radians().sin_cos();
        let warp = [[1.3 * c, -1.3 * s], [1.3 * s, 1.3 * c]];
        let back = mat::inv(&warp);
        let (a, b) = (picture(400, 400, &f), picture(400, 400, |x, y| {
            let p = mat::vec_mul(&back, &[x - 200.0, y - 200.0]);
            f(p[0] + 200.0, p[1] + 200.0)
        }));
        let uv = [221.0, 187.0];
        let to = mat::vec_mul(&warp, &[21.0, -13.0]).map(|v| v + 200.0);
        let g = align(&piece(&a, uv, warp), &b, [to[0] + 2.0, to[1] - 1.5]);
        assert!((g.uv[0] - to[0]).hypot(g.uv[1] - to[1]) < 0.05 && g.alike > 0.98, "{g:?} {to:?}");
        assert!(align(&piece(&a, uv, mat::eye()), &b, to).alike < g.alike - 0.02);
    }

    #[test]
    fn a_piece_far_from_where_it_is_expected_is_found_coarsely_and_not_where_nothing_may_be_seen() {
        let g = field(5);
        let f = &|x: f64, y: f64| g(x / 3.0, y / 3.0);
        let (a, b) = (picture(320, 260, f), picture(320, 260, |x, y| f(x - 40.0, y + 24.0)));
        let mut r = Rng(9);
        for _ in 0..12 {
            let uv = [r.within(70.0, 210.0), r.within(90.0, 190.0)];
            let p = piece(&a, uv, mat::eye());
            let m = slide(&p, &b, uv, 2, 12, &Mask::new(320, 260, true));
            let k = (0..m.alike.len()).max_by(|&i, &j| m.alike[i].total_cmp(&m.alike[j])).unwrap();
            let (x, y) = ((k % 25) as f64 - 12.0 - m.off[0], (k / 25) as f64 - 12.0 - m.off[1]);
            assert!((x - 10.0).abs() < 1.0 && (y + 6.0).abs() < 1.0, "{x} {y}");
            assert!(slide(&p, &b, uv, 2, 12, &Mask::new(320, 260, false)).alike.iter().all(|v| *v == 0.0));
        }
        // about a place outside the picture only what is inside counts
        let m = slide(&piece(&a, [100.0, 100.0], mat::eye()), &b, [-20.0, 100.0], 2, 12, &Mask::new(320, 260, true));
        assert!((0..625).all(|k| k % 25 >= 17 || m.alike[k] == 0.0) && m.alike.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn a_corner_tells_both_ways_and_an_edge_only_across() {
        let c = information(&[[20000.0, 0.0], [0.0, 20000.0]]);
        let e = information(&[[20000.0, 0.0], [0.0, 0.0]]);
        assert!(c[0][0] > 13.0 && c[1][1] > 13.0 && e[0][0] > 13.0 && e[1][1] < 0.5 && e[0][1].abs() < 1e-9);
    }
}
