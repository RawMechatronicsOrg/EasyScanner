//! Two maps of one scene, made apart, laid on each other by what their points look like.
//!
//! Both know which way is down and, by the gyroscope, nearly how they are turned to each other; the laser gave both their
//! size. So a point's surroundings are drawn as they are from above, in millimetres and turned to the map's own axes, and
//! compared as such: a view from another side or from farther gives nearly the same. What is left to find is a shift and a
//! turn of a few degrees, and many wrong pairs do no harm: they do not agree on one.

use rayon::prelude::*;
use scan_algo::geom::{IDENTITY, M3, Pose, V3, add, cross, mat_mul, mat_vec, norm, rodrigues, scale, sub};

use crate::geom::{Camera, M2, V2, log, ortho, slopes};
use crate::image::{Crop, LEVELS, down};
use crate::mat::{self, M};

/// A piece is so many samples across, one every so many mm.
const SIDE: usize = 16;
const STEP_MM: f64 = 1.1;
/// With a sample more on each side for the slopes.
const WIDE: usize = SIDE + 2;
/// How far about its middle a kept picture's crop reaches, px of each level.
const INSIDE: f64 = 15.5;
/// The table seen more slantingly than this, one to so many, is drawn as if at that: what is there rather stands up from it.
const SLANT: f64 = 3.0;
const LONG: usize = 128;
/// A description's length, as whole numbers.
const UNIT: f32 = 1024.0;
/// A piece is another's only if no piece from elsewhere, so many mm away or more, is nearly as like it.
const RATIO: f64 = 0.85;
const ELSEWHERE_MM: f64 = 5.0;
/// Pairs looked at, the most alike of them.
const PAIRS: usize = 1500;
/// How far the maps may be turned to each other, and how far that is held to be likely.
const TURN_MOST: f64 = 6.5 * std::f64::consts::PI / 180.0;
const TURN: f64 = 3.0 * std::f64::consts::PI / 180.0;
/// The same point is within this in both maps, mm.
const SAME_MM: f64 = 3.0;
/// So many pairs at least, spread so far along two directions, mm (one sigma).
const LEAST: usize = 12;
const SPREAD_MM: [f64; 2] = [15.0, 8.0];
/// Another place so far aside, mm, with this share of the pairs, and neither is taken.
const ASIDE_MM: f64 = 15.0;
const RIVAL: f64 = 0.7;
/// So many places are tried.
const PLACES: usize = 12;

/// A look of a map's point: its place in that map, mm, and the kept picture it was seen in, from which pose and where.
pub struct Look<'a> {
    pub point: usize,
    pub x: V3,
    pub of: &'a Crop,
    pub uv: V2,
    pub pose: &'a Pose,
}

#[derive(Clone)]
struct Drawn {
    point: usize,
    x: V3,
    like: [i16; LONG],
}

/// What a map's points look like.
#[derive(Clone, Default)]
pub struct Sketch {
    looks: Vec<Drawn>,
}

impl Sketch {
    /// A look with nothing in it to tell it by is left out.
    pub fn add(&mut self, cam: &Camera, look: &Look) {
        let y = look.pose.to_cam(look.x);
        if y[2] > 1.0
            && let Some(like) = describe(look.of, look.uv, &above(cam.f(), y, &look.pose.r))
        {
            self.looks.push(Drawn { point: look.point, x: look.x, like });
        }
    }

    /// How many looks it has.
    pub fn len(&self) -> usize {
        self.looks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.looks.is_empty()
    }
}

/// How a mm along the map's x and y, on a table through the point at `y` in the camera's frame, moves its pixel.
fn above(f: f64, y: V3, r: &M3) -> M2 {
    let j = mat::mul(&slopes(f, y).1, r);
    let a = [[j[0][0], j[0][1]], [j[1][0], j[1][1]]];
    // its longest and its shortest step, and the directions these go in the picture
    let (w, v) = mat::eigen2(&mat::mul(&mat::tr(&a), &a));
    let far = v[1];
    let long = w[1].max(1e-12).sqrt();
    let u = mat::vec_mul(&a, &far).map(|x| x / long);
    let side = if a[0][0] * a[1][1] - a[0][1] * a[1][0] < 0.0 { -1.0 } else { 1.0 };
    let short = w[0].max(0.0).sqrt().max(long / SLANT);
    let (n, un) = ([-far[1], far[0]], [-u[1] * side, u[0] * side]);
    std::array::from_fn(|i| std::array::from_fn(|k| long * u[i] * far[k] + short * un[i] * n[k]))
}

/// The slopes of the piece about `uv`, its samples along `step` (px a mm): 4 x 4 places, 8 directions.
fn describe(of: &Crop, uv: V2, step: &M2) -> Option<[i16; LONG]> {
    let step = mat::scaled(step, STEP_MM);
    // the finest level whose crop has all of it
    let half = 0.5 * (WIDE - 1) as f64;
    let reach = half * (0..2).map(|i| step[i][0].abs() + step[i][1].abs()).fold(0.0, f64::max);
    let level = (0..LEVELS - 1).find(|l| reach * 0.5f64.powi(*l as i32) <= INSIDE).unwrap_or(LEVELS - 1);
    let small = 0.5f64.powi(level as i32);
    let (view, at) = of.view(level, down(uv, level));
    // from very near even the coarsest has not: drawn smaller then
    let s = mat::scaled(&step, small * (INSIDE / (reach * small)).min(1.0));
    let last = view.w as f32 - 1.001;
    let mut g = [[0f32; WIDE]; WIDE];
    for (j, row) in g.iter_mut().enumerate() {
        let b = j as f64 - half;
        for (i, o) in row.iter_mut().enumerate() {
            let a = i as f64 - half;
            let (x, y) = (at[0] + s[0][0] * a + s[0][1] * b, at[1] + s[1][0] * a + s[1][1] * b);
            *o = view.inside((x as f32).clamp(0.0, last), (y as f32).clamp(0.0, last));
        }
    }
    let mut h = [[0f32; 8]; 16];
    // each sample's two nearest of four cells, by how near, and less far from the middle
    let cells: [([usize; 2], [f32; 2]); SIDE] = std::array::from_fn(|i| {
        let c = (i as f32 - 7.5) / 4.0;
        let (low, k) = ((c + 1.5).floor(), (c + 1.5) - (c + 1.5).floor());
        let fade = (-c * c / 8.0).exp();
        let there = |v: f32| (0.0..4.0).contains(&v);
        let (p, q) = (low, low + 1.0);
        ([p.clamp(0.0, 3.0) as usize, q.clamp(0.0, 3.0) as usize], [if there(p) { (1.0 - k) * fade } else { 0.0 }, if there(q) { k * fade } else { 0.0 }])
    });
    let mut all = 0.0;
    for j in 0..SIDE {
        for i in 0..SIDE {
            let (gx, gy) = (g[j + 1][i + 2] - g[j + 1][i], g[j + 2][i + 1] - g[j][i + 1]);
            let e = gx * gx + gy * gy;
            all += e;
            // a slope counts for the directions near its own: its cube along each, over its square
            let k = 1.0 / (e + 1e-3);
            const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
            let (p, q) = (D * (gx + gy), D * (gy - gx));
            let c = [gx, p, gy, q, -gx, -p, -gy, -q].map(|v| v.max(0.0)).map(|v| v * v * v * k);
            for (y, wy) in cells[j].0.into_iter().zip(cells[j].1) {
                for (x, wx) in cells[i].0.into_iter().zip(cells[i].1) {
                    h[4 * y + x].iter_mut().zip(c).for_each(|(h, c)| *h += wx * wy * c);
                }
            }
        }
    }
    // less than two grey levels a sample is the picture's noise
    if all < (4 * SIDE * SIDE) as f32 {
        return None;
    }
    let h = h.as_flattened_mut();
    let long = |h: &[f32]| h.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    let n = long(h);
    h.iter_mut().for_each(|v| *v = (*v / n).min(0.2).sqrt());
    let n = UNIT / long(h);
    Some(std::array::from_fn(|i| (h[i] * n).round() as i16))
}

fn alike(a: &[i16; LONG], b: &[i16; LONG]) -> i32 {
    a.iter().zip(b).map(|(a, b)| *a as i32 * *b as i32).sum()
}

/// A point of the new map and one of the old that look the same.
struct Pair {
    new: usize,
    old: usize,
    x: V3,
    y: V3,
    like: i32,
}

fn pairs(new: &Sketch, old: &Sketch) -> Vec<Pair> {
    let unlike = |s: i32| (1.0 - s as f64 / (UNIT * UNIT) as f64).max(0.0);
    // for each new look its nearest old one, if no other place is as near; for each old look its nearest new one
    type Best = (i32, usize);
    let (mut near, back): (Vec<(usize, usize, i32)>, Vec<Best>) = new
        .looks
        .par_iter()
        .enumerate()
        .with_min_len(32)
        .fold(
            || (Vec::new(), vec![(-1, 0); old.looks.len()], vec![0i32; old.looks.len()]),
            |(mut near, mut back, mut row), (i, a)| {
                let mut top: Best = (-1, 0);
                for (j, (b, (s, back))) in old.looks.iter().zip(row.iter_mut().zip(&mut back)).enumerate() {
                    *s = alike(&a.like, &b.like);
                    top = top.max((*s, j));
                    *back = (*back).max((*s, i));
                }
                if top.0 > 0 {
                    let there = &old.looks[top.1];
                    let mut second = 0;
                    for (b, s) in old.looks.iter().zip(&row) {
                        if *s > second && b.point != there.point && norm(sub(b.x, there.x)) > ELSEWHERE_MM {
                            second = *s;
                        }
                    }
                    if unlike(top.0) < RATIO * RATIO * unlike(second) {
                        near.push((i, top.1, top.0));
                    }
                }
                (near, back, row)
            },
        )
        .map(|(near, back, _)| (near, back))
        .reduce(
            || (Vec::new(), vec![(-1, 0); old.looks.len()]),
            |(mut a, mut b), (c, d)| {
                a.extend(c);
                b.iter_mut().zip(d).for_each(|(b, d)| *b = (*b).max(d));
                (a, b)
            },
        );
    near.retain(|(i, j, _)| new.looks[back[*j].1].point == new.looks[*i].point);
    // the most alike first; once for two points
    near.sort_unstable_by(|a, b| b.2.cmp(&a.2).then((a.0, a.1).cmp(&(b.0, b.1))));
    let mut had = std::collections::HashSet::new();
    near.into_iter()
        .map(|(i, j, like)| (&new.looks[i], &old.looks[j], like))
        .filter(|(a, b, _)| had.insert((a.point, b.point)))
        .take(PAIRS)
        .map(|(a, b, like)| Pair { new: a.point, old: b.point, x: a.x, y: b.x, like })
        .collect()
}

/// `x_old = by.to_cam(x_new)`.
#[derive(Clone, Debug)]
pub struct Met {
    pub by: Pose,
    /// The points that are the same, by their numbers in the new and in the old.
    pub pairs: Vec<(usize, usize)>,
    pub rms_mm: f64,
}

/// A place of the new map in the old, and the pairs that agree on it.
struct Place {
    by: Pose,
    good: Vec<usize>,
    /// How many points that is: one may be in several pairs.
    points: usize,
    middle: V3,
}

/// From a shift that puts `p[at]` right, to what the pairs about it agree on.
fn settle(p: &[Pair], at: usize) -> Option<Place> {
    let (from, to) = (p[at].x, p[at].y);
    let mut by = Pose { r: IDENTITY, t: sub(to, from) };
    let miss = |by: &Pose, q: &Pair| sub(by.to_cam(q.x), q.y);
    let mut good: Vec<usize> = (0..p.len()).filter(|i| norm(miss(&by, &p[*i])) < open(&p[*i], from)).collect();
    for gate in [12.0, 8.0, 6.0, 4.5, SAME_MM, SAME_MM, SAME_MM, SAME_MM] {
        if good.len() < 4 {
            return None;
        }
        let c = scale(good.iter().fold([0.0; 3], |s, i| add(s, by.to_cam(p[*i].x))), 1.0 / good.len() as f64);
        let mut h: M<6, 6> = mat::diag([1e-9; 6]);
        let mut g = [0.0; 6];
        for q in good.iter().map(|i| &p[*i]) {
            let (e, x) = (miss(&by, q), sub(by.to_cam(q.x), c));
            let w = 1.0 / (1.0 + (norm(e) / (0.5 * gate)).powi(2));
            // e + turn x X + shift
            let j: M<3, 6> = std::array::from_fn(|i| {
                let mut unit = [0.0; 3];
                unit[i] = 1.0;
                let a = cross(x, unit);
                [a[0], a[1], a[2], unit[0], unit[1], unit[2]]
            });
            for a in 0..6 {
                g[a] += w * (0..3).map(|i| j[i][a] * e[i]).sum::<f64>();
                for b in 0..6 {
                    h[a][b] += w * (0..3).map(|i| j[i][a] * j[i][b]).sum::<f64>();
                }
            }
        }
        // the maps are hardly turned to each other
        let hold = (0.5 * SAME_MM / TURN).powi(2);
        let turned = log(&by.r);
        for i in 0..3 {
            h[i][i] += hold;
            g[i] += hold * turned[i];
        }
        let s = mat::solve_vec(&h, &g)?;
        let turn = rodrigues([-s[0], -s[1], -s[2]]);
        // about the middle of the pairs
        by = Pose { r: ortho(&mat_mul(&turn, &by.r)), t: sub(add(mat_vec(&turn, sub(by.t, c)), c), [s[3], s[4], s[5]]) };
        if norm(log(&by.r)) > TURN_MOST {
            return None;
        }
        good = (0..p.len()).filter(|i| norm(miss(&by, &p[*i])) < gate).collect();
    }
    let count = |of: &dyn Fn(&Pair) -> usize| good.iter().map(|i| of(&p[*i])).collect::<std::collections::HashSet<_>>().len();
    let points = count(&|q| q.new).min(count(&|q| q.old));
    let middle = scale(good.iter().fold([0.0; 3], |s, i| add(s, p[*i].x)), 1.0 / good.len().max(1) as f64);
    Some(Place { by, good, points, middle })
}

/// How far a pair may be from a shift that is right at `from`, mm: the turn is not known yet.
fn open(q: &Pair, from: V3) -> f64 {
    4.0 + 0.07 * norm(sub(q.x, from))
}

/// Where the map `new` lies in the map `old`; `None` where they share too little, or two places are about as good.
pub fn meet(new: &Sketch, old: &Sketch) -> Option<Met> {
    let p = pairs(new, old);
    if p.len() < LEAST {
        return None;
    }
    // each pair's shift, by how many others are about it; the nearer ones say more
    let votes: Vec<f64> = p
        .par_iter()
        .with_min_len(16)
        .map(|a| {
            let d = sub(a.y, a.x);
            p.iter()
                .map(|b| {
                    let (e, far) = (norm(sub(sub(b.y, b.x), d)), open(b, a.x));
                    if e < far { (1.0 - e / far) * 4.0 / far } else { 0.0 }
                })
                .sum()
        })
        .collect();
    let mut by_votes: Vec<usize> = (0..p.len()).collect();
    by_votes.sort_unstable_by(|a, b| votes[*b].total_cmp(&votes[*a]).then(p[*b].like.cmp(&p[*a].like)));
    // one start for each shift, not many for the best
    let mut starts: Vec<usize> = Vec::new();
    for i in by_votes {
        if starts.iter().all(|s| norm(sub(sub(p[i].y, p[i].x), sub(p[*s].y, p[*s].x))) > 0.5 * ASIDE_MM) {
            starts.push(i);
            if starts.len() == PLACES {
                break;
            }
        }
    }
    let mut places: Vec<Place> = starts.par_iter().filter_map(|i| settle(&p, *i)).collect();
    places.sort_by_key(|q| std::cmp::Reverse((q.points, q.good.len())));
    let best = places.first().filter(|b| b.points >= LEAST)?;
    let aside = |q: &Place| norm(sub(q.by.to_cam(best.middle), best.by.to_cam(best.middle))) > ASIDE_MM;
    if places[1..].iter().any(|q| q.points as f64 >= RIVAL * best.points as f64 && aside(q)) {
        return None;
    }
    let mut spread = [[0.0; 3]; 3];
    for i in &best.good {
        let d = sub(p[*i].x, best.middle);
        spread = std::array::from_fn(|a| std::array::from_fn(|b| spread[a][b] + d[a] * d[b] / best.good.len() as f64));
    }
    let wide = mat::eigen3(&spread);
    if wide[2] < SPREAD_MM[0].powi(2) || wide[1] < SPREAD_MM[1].powi(2) {
        return None;
    }
    let off2 = best.good.iter().map(|i| norm(sub(best.by.to_cam(p[*i].x), p[*i].y)).powi(2)).sum::<f64>();
    Some(Met { by: best.by, pairs: best.good.iter().map(|i| (p[*i].new, p[*i].old)).collect(), rms_mm: (off2 / best.good.len() as f64).sqrt() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::tests::looking;
    use crate::geom::{STILL, project};
    use crate::image::{Grey, Mask, Pyramid, corners};
    use crate::rng::Rng;
    use scan_algo::geom::{Intrinsics, mat_t_vec};

    const W: usize = 960;
    const H: usize = 720;
    const F: f64 = 729.0;

    fn camera() -> Camera {
        Camera::new(&Intrinsics { fx: F, fy: F, cx: 480.0, cy: 360.0, dist: [0.0; 5], width: W as f64, height: H as f64 }, W, H)
    }

    /// A flat scene of 1600 x 1600 mm, a pixel a mm, the map's zero at (600, 600).
    fn blots(seed: u64) -> Grey {
        let mut r = Rng(seed);
        let g = Grey { w: 330, h: 330, px: (0..330 * 330).map(|_| r.within(0.0, 255.0) as u8).collect() };
        Grey { w: 1600, h: 1600, px: (0..1600 * 1600).map(|k| ((g.view().inside((k % 1600) as f32 / 5.0, (k / 1600) as f32 / 5.0) - 128.0) * 1.3 + 128.0).clamp(0.0, 255.0) as u8).collect() }
    }

    fn chequers() -> Grey {
        Grey { w: 1600, h: 1600, px: (0..1600 * 1600).map(|k| if (k % 1600 / 45 + k / 1600 / 45) % 2 == 0 { 190 } else { 60 }).collect() }
    }

    /// Where the pixel's ray meets the scene.
    fn onto(p: &Pose, px: V2) -> V3 {
        let c = p.camera_position();
        let d = mat_t_vec(&p.r, [(px[0] - 480.0) / F, (px[1] - 360.0) / F, 1.0]);
        add(c, scale(d, -c[2] / d[2]))
    }

    fn filmed(scene: &Grey, p: &Pose) -> Pyramid {
        let mut px = vec![0u8; W * H];
        px.par_chunks_mut(W).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let q = onto(p, [x as f64, y as f64]);
                *o = scene.view().at((q[0] + 600.0) as f32, (q[1] + 600.0) as f32).round() as u8;
            }
        });
        Pyramid::of(Grey { w: W, h: H, px })
    }

    /// A map of `scene` by pictures from `views`, in a frame of its own: `x_scene = by.to_cam(x_map)`. Its places are `off` mm off.
    fn map(scene: &Grey, views: &[Pose], by: &Pose, off: f64, seed: u64) -> Sketch {
        let (cam, mut r, mut s, mut n) = (camera(), Rng(seed), Sketch::default(), 0);
        let own = |x: V3| mat_t_vec(&by.r, sub(x, by.t));
        let shots: Vec<Pyramid> = views.iter().map(|p| filmed(scene, p)).collect();
        for (k, p) in views.iter().enumerate() {
            for uv in corners(&shots[k].0[0], &Mask::new(W, H, true), [30, 30, W - 60, H - 60], 330, 14.0) {
                let x = onto(p, uv);
                let told = add(own(x), std::array::from_fn(|_| r.within(-1.7, 1.7) * off));
                for (q, shot) in views.iter().zip(&shots) {
                    let uv = project(&cam, q, x, &STILL);
                    if uv[0] > 8.0 && uv[1] > 8.0 && uv[0] < W as f64 - 9.0 && uv[1] < H as f64 - 9.0 {
                        let pose = Pose { r: mat_mul(&q.r, &by.r), t: add(mat_vec(&q.r, by.t), q.t) };
                        s.add(&cam, &Look { point: n, x: told, of: &Crop::of(shot, uv), uv, pose: &pose });
                    }
                }
                n += 1;
            }
        }
        s
    }

    fn views(turn: V3, c: V3) -> Vec<Pose> {
        (0..3).map(|i| looking(mat_mul(&rodrigues([0.12 * i as f64, 0.1 * i as f64, 0.0]), &rodrigues(turn)), add(c, [12.0 * i as f64, -15.0 * i as f64, 14.0 * i as f64]))).collect()
    }

    const NONE: Pose = Pose { r: IDENTITY, t: [0.0; 3] };

    #[test]
    fn two_maps_of_one_scene_meet() {
        let scene = blots(5);
        // the second from another side, turned by a third of a circle and farther off
        let old = map(&scene, &views([0.35, 0.1, -0.2], [150.0, 160.0, -330.0]), &NONE, 1.0, 1);
        for (deg, shift) in [(2.0, [40.0, -25.0, 10.0]), (5.5, [-160.0, 90.0, -30.0]), (0.0, [0.0; 3])] {
            let by = Pose { r: rodrigues(scale([0.5, -0.4, 0.768], f64::to_radians(deg))), t: shift };
            let new = map(&scene, &views([-0.3, 0.15, 1.9], [190.0, 230.0, -400.0]), &by, 1.0, 2);
            let t = std::time::Instant::now();
            let m = meet(&new, &old).expect("they share half of the table");
            println!("{deg} deg: {} and {} looks, {} pairs, {:.2} mm, {:.1} ms", new.len(), old.len(), m.pairs.len(), m.rms_mm, t.elapsed().as_secs_f64() * 1e3);
            for x in [[50.0, 50.0, 0.0], [300.0, 100.0, 0.0], [170.0, 350.0, -60.0], [170.0, 200.0, 0.0]] {
                let own = mat_t_vec(&by.r, sub(x, by.t));
                assert!(norm(sub(m.by.to_cam(own), x)) < 1.0, "{deg}: {x:?} at {:?}", m.by.to_cam(own));
            }
            assert!(m.pairs.len() > 40 && m.rms_mm < 2.5);
        }
    }

    #[test]
    fn other_scenes_and_one_that_repeats_do_not() {
        let (a, b) = (views([0.35, 0.1, -0.2], [150.0, 160.0, -330.0]), views([0.3, -0.1, 0.4], [190.0, 200.0, -360.0]));
        assert!(meet(&map(&blots(5), &a, &NONE, 1.0, 1), &map(&blots(6), &b, &NONE, 1.0, 2)).is_none());
        assert!(meet(&map(&chequers(), &a, &NONE, 1.0, 1), &map(&chequers(), &b, &NONE, 1.0, 2)).is_none());
        assert!(meet(&Sketch::default(), &Sketch::default()).is_none());
    }

    #[test]
    fn a_step_on_the_table_is_drawn_as_it_is_seen_but_not_from_too_low() {
        let (cam, x) = (camera(), [150.0, 180.0, 0.0]);
        for (tilt, seen) in [(0.0, true), (0.9, true), (1.4, false)] {
            let r = mat_mul(&rodrigues([tilt, 0.0, 0.0]), &rodrigues([0.0, 0.0, 0.7]));
            let p = Pose { r, t: sub([20.0, -30.0, 350.0], mat_vec(&r, x)) };
            let a = above(F, p.to_cam(x), &p.r);
            let at = |d: V3| project(&cam, &p, add(x, d), &STILL);
            let (o, u, v) = (at([0.0; 3]), at([0.1, 0.0, 0.0]), at([0.0, 0.1, 0.0]));
            let off = (0..2).map(|i| (a[i][0] - 10.0 * (u[i] - o[i])).abs() + (a[i][1] - 10.0 * (v[i] - o[i])).abs()).sum::<f64>();
            assert_eq!(off < 0.02, seen, "{tilt}: {off}");
            let w = mat::eigen2(&mat::mul(&mat::tr(&a), &a)).0;
            assert!((w[1] / w[0]).sqrt() < SLANT + 1e-6);
        }
    }
}
