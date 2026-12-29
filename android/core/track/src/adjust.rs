//! The bundle adjustment: the kept pictures' poses and the points' places
//! found together from all their sightings.
//!
//! Every sighting pulls on the pose of its picture and on the place of its
//! point. The points are many but do not pull on each other, so they are
//! eliminated and what is left to solve is six numbers a picture.

use rayon::prelude::*;
use scan_algo::geom::{M3, Pose, V3, cross, mat_mul, mat_t_vec, mat_vec, norm, rodrigues, sub, transpose};

use crate::geom::{M2, V2, log, ortho, slopes, square};
use crate::mat::{self, M};

/// A point seen in the picture `k` along the ray `z` (x/z, y/z), known to `w` (1/px2).
#[derive(Clone, Copy, Debug)]
pub struct Sighting {
    pub k: usize,
    pub z: V2,
    pub w: M2,
}

/// A point `z` mm deep in the picture `k`, by the laser, known to `w` (1/mm2).
#[derive(Clone, Copy, Debug)]
pub struct Deep {
    pub k: usize,
    pub z: f64,
    pub w: f64,
}

#[derive(Clone, Debug)]
pub struct Point {
    pub x: V3,
    pub seen: Vec<Sighting>,
    pub deep: Vec<Deep>,
    /// What is known of its place in the end, 1/mm2, and each sighting's error in its own sigmas.
    pub h: M3,
    pub error: Vec<f64>,
}

/// The picture `b` was turned by `by` from the picture `a`, known to `w` (1/rad2).
pub struct Turn {
    pub a: usize,
    pub b: usize,
    pub by: M3,
    pub w: f64,
}

/// What one sighting tells of a picture that moves, by its slot: what it shares with the point, and its own.
struct Share {
    k: usize,
    c: M<6, 3>,
    h: M<6, 6>,
    g: [f64; 6],
}

/// What one point leaves to its pictures once it is eliminated.
struct Pulled {
    h_inv: M3,
    g: V3,
    of: Vec<Share>,
}

/// `poses`: those of `free` may move. Each point is held where it was by `hold` (1/mm2).
pub fn adjust(f: f64, poses: &mut [Pose], free: &[usize], points: &mut [Point], hold: f64, turns: &[Turn], iters: usize) {
    const ROBUST: f64 = 2.0;
    let n = free.len();
    let mut slot = vec![usize::MAX; poses.len()];
    free.iter().enumerate().for_each(|(i, k)| slot[*k] = i);
    let start: Vec<V3> = points.iter().map(|p| p.x).collect();
    for it in 0..=iters {
        let of: Vec<Pulled> = points
            .par_iter_mut()
            .with_min_len(32)
            .zip(&start)
            .map(|(p, x0)| {
                let mut h = mat::diag([hold; 3]);
                let mut g = mat::vec_mul(&h, &sub(p.x, *x0));
                let mut of = Vec::new();
                p.error.clear();
                let mut tell = |k: usize, (jc, j): (M<2, 6>, M<2, 3>), w: &M2, r: V2| {
                    let jx = mat::mul(&j, &poses[k].r);
                    crate::geom::pull(&mut h, &mut g, &jx, w, r);
                    let k = slot[k];
                    if k != usize::MAX && it < iters {
                        let (mut a, mut b) = ([[0.0; 6]; 6], [0.0; 6]);
                        crate::geom::pull(&mut a, &mut b, &jc, w, r);
                        of.push(Share { k, c: mat::mul(&mat::mul(&mat::tr(&jc), w), &jx), h: a, g: b });
                    }
                };
                for s in &p.seen {
                    let y = poses[s.k].to_cam(p.x);
                    let iz = 1.0 / y[2].max(1.0);
                    let r = [f * (y[0] * iz - s.z[0]), f * (y[1] * iz - s.z[1])];
                    let e2 = square(r, &s.w);
                    p.error.push(e2.sqrt());
                    let w = mat::scaled(&s.w, 1.0 / (1.0 + e2 / (ROBUST * ROBUST)));
                    tell(s.k, slopes(f, y), &w, r);
                }
                for d in &p.deep {
                    let y = poses[d.k].to_cam(p.x);
                    let r = y[2] - d.z;
                    let w = d.w / (1.0 + r * r * d.w / (ROBUST * ROBUST));
                    let c = cross(y, [0.0, 0.0, 1.0]);
                    tell(d.k, ([[c[0], c[1], c[2], 0.0, 0.0, 1.0], [0.0; 6]], [[0.0, 0.0, 1.0], [0.0; 3]]), &[[w, 0.0], [0.0, 0.0]], [r, 0.0]);
                }
                p.h = h;
                Pulled { h_inv: mat::inv(&h), g, of }
            })
            .collect();
        if it == iters {
            return;
        }
        let m = 6 * n;
        let mut dc = vec![0.0; m];
        if n > 0 {
            let mut a = vec![0.0; m * m];
            for (i, row) in a.chunks_exact_mut(m).enumerate() {
                row[i] = 1e-6;
            }
            let block = |a: &mut [f64], p: usize, q: usize, b: &dyn Fn(usize, usize) -> f64| {
                for i in 0..6 {
                    for j in 0..6 {
                        a[(6 * p + i) * m + 6 * q + j] += b(i, j);
                    }
                }
            };
            for p in &of {
                for s in &p.of {
                    let ch = mat::mul(&s.c, &p.h_inv);
                    let g = mat::vec_mul(&ch, &p.g);
                    block(&mut a, s.k, s.k, &|i, j| s.h[i][j]);
                    (0..6).for_each(|i| dc[6 * s.k + i] += s.g[i] - g[i]);
                    // the lower half alone is read
                    for q in p.of.iter().filter(|q| q.k <= s.k) {
                        let both = mat::mul(&ch, &mat::tr(&q.c));
                        block(&mut a, s.k, q.k, &|i, j| -both[i][j]);
                    }
                }
            }
            for t in turns {
                let e = log(&mat_mul(&poses[t.b].r, &transpose(&mat_mul(&t.by, &poses[t.a].r))));
                let (p, q) = (slot[t.a], slot[t.b]);
                if p != usize::MAX {
                    let g = mat_t_vec(&t.by, e);
                    for i in 0..3 {
                        a[(6 * p + i) * m + 6 * p + i] += t.w;
                        dc[6 * p + i] -= t.w * g[i];
                    }
                }
                if q != usize::MAX {
                    for i in 0..3 {
                        a[(6 * q + i) * m + 6 * q + i] += t.w;
                        dc[6 * q + i] += t.w * e[i];
                    }
                }
                if p != usize::MAX && q != usize::MAX {
                    // the later picture's rows
                    let (row, col, by) = if q > p { (q, p, t.by) } else { (p, q, transpose(&t.by)) };
                    for i in 0..3 {
                        for j in 0..3 {
                            a[(6 * row + i) * m + 6 * col + j] -= t.w * by[i][j];
                        }
                    }
                }
            }
            if !mat::cholesky_solve(&mut a, &mut dc) {
                return;
            }
            for (i, k) in free.iter().enumerate() {
                let d = &dc[6 * i..6 * i + 6];
                let turn = rodrigues([-d[0], -d[1], -d[2]]);
                let p = &mut poses[*k];
                *p = Pose { r: ortho(&mat_mul(&turn, &p.r)), t: sub(mat_vec(&turn, p.t), [d[3], d[4], d[5]]) };
            }
        }
        points.par_iter_mut().with_min_len(64).zip(&of).for_each(|(p, o)| {
            let mut g = o.g;
            for s in &o.of {
                for (i, g) in g.iter_mut().enumerate() {
                    *g -= (0..6).map(|a| s.c[a][i] * dc[6 * s.k + a]).sum::<f64>();
                }
            }
            let d = mat_vec(&o.h_inv, g);
            // a point hardly seen from two sides may be thrown far: a step at a time
            let k = (50.0 / norm(d).max(1e-9)).min(1.0);
            p.x = sub(p.x, d.map(|v| v * k));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::tests::looking;
    use crate::rng::Rng;

    #[test]
    fn poses_and_places_come_back() {
        let mut r = Rng(1);
        let x: Vec<V3> = (0..150).map(|_| [r.within(-150.0, 150.0), r.within(-150.0, 150.0), r.within(-60.0, 20.0)]).collect();
        let truth: Vec<Pose> = (0..10).map(|i| looking(rodrigues([0.3, 0.02 * i as f64, 0.03 * i as f64]), [-60.0 + 12.0 * i as f64, 20.0, -350.0])).collect();
        let free: Vec<usize> = (3..10).collect();
        for tied in [false, true] {
            let mut poses = truth.clone();
            for k in &free {
                let turn = rodrigues(std::array::from_fn(|_| r.within(-0.015, 0.015)));
                poses[*k] = Pose { r: mat_mul(&turn, &truth[*k].r), t: std::array::from_fn(|i| truth[*k].t[i] + r.within(-5.0, 5.0)) };
            }
            let mut points: Vec<Point> = x
                .iter()
                .map(|p| Point {
                    x: std::array::from_fn(|i| p[i] + r.within(-7.0, 7.0)),
                    seen: truth.iter().enumerate().map(|(k, t)| {
                        let y = t.to_cam(*p);
                        Sighting { k, z: [y[0] / y[2], y[1] / y[2]], w: [[4.0, 0.0], [0.0, 4.0]] }
                    }).collect(),
                    deep: Vec::new(),
                    h: [[0.0; 3]; 3],
                    error: Vec::new(),
                })
                .collect();
            let turns: Vec<Turn> = free.iter().filter(|_| tied).map(|&b| Turn { a: b - 1, b, by: mat_mul(&truth[b].r, &transpose(&truth[b - 1].r)), w: 1e6 }).collect();
            adjust(729.0, &mut poses, &free, &mut points, 1e-6, &turns, 8);
            assert!(points.iter().zip(&x).all(|(p, x)| norm(sub(p.x, *x)) < 1e-3 && p.error.iter().all(|e| *e < 1e-3)));
            assert!(poses.iter().zip(&truth).all(|(a, b)| norm(sub(a.t, b.t)) < 1e-3 && norm(log(&mat_mul(&a.r, &transpose(&b.r)))) < 1e-5));
        }
    }

    /// With one picture held nothing tells the size but the depths of a few points.
    #[test]
    fn a_few_depths_tell_the_size() {
        let mut r = Rng(2);
        let x: Vec<V3> = (0..150).map(|_| [r.within(-150.0, 150.0), r.within(-150.0, 150.0), r.within(-60.0, 20.0)]).collect();
        let truth: Vec<Pose> = (0..10).map(|i| looking(rodrigues([0.3, 0.02 * i as f64, 0.03 * i as f64]), [-60.0 + 12.0 * i as f64, 20.0, -350.0])).collect();
        let c = truth[0].camera_position();
        // everything a tenth larger about the first picture's place: each picture sees the same
        let larger = |p: V3| std::array::from_fn(|i| c[i] + 1.1 * (p[i] - c[i]));
        let mut poses: Vec<Pose> = truth.iter().map(|t| looking(t.r, larger(t.camera_position()))).collect();
        let mut points: Vec<Point> = x
            .iter()
            .enumerate()
            .map(|(i, p)| Point {
                x: larger(*p),
                seen: truth.iter().enumerate().map(|(k, t)| {
                    let y = t.to_cam(*p);
                    Sighting { k, z: [y[0] / y[2], y[1] / y[2]], w: [[4.0, 0.0], [0.0, 4.0]] }
                }).collect(),
                deep: (i % 5 == 0).then(|| Deep { k: i % 10, z: truth[i % 10].to_cam(*p)[2], w: 0.5 }).into_iter().collect(),
                h: [[0.0; 3]; 3],
                error: Vec::new(),
            })
            .collect();
        adjust(729.0, &mut poses, &(1..10).collect::<Vec<_>>(), &mut points, 1e-9, &[], 25);
        assert!(points.iter().zip(&x).all(|(p, x)| norm(sub(p.x, *x)) < 0.05), "{:?}", norm(sub(points[0].x, x[0])));
        assert!(poses.iter().zip(&truth).all(|(a, b)| norm(sub(a.t, b.t)) < 0.05));
    }
}
