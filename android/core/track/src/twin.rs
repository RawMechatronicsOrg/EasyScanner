//! What the camera should see, by a model of what stands about: the room's twin.
//!
//! The map is points, and points do not know what hides what. The twin does: along a ray it says how far off the first
//! surface is ([`Sight`]). In each frame it is asked along the rays to the points looked for, and along those of the
//! laser's line. What it says is written down beside what was found; only where it is to help ([`Twin::helps`]) are the
//! points it has hidden not looked for, and then they are none that were missed. It never moves the pose.
//!
//! Its frame is that of the first map, the board's: in a part of the way that is not laid on that yet it is not asked.
//! Who knows the surfaces is not this crate's matter: `android/twin` has one.

use std::fmt::Debug;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use scan_algo::geom::{Pose, V3, add, dot, mat_t_vec, norm, normalize, scale, sub};
use serde::Serialize;

use crate::geom::{Camera, Motion, V2};
use crate::mat::median;
use crate::tracker::Lit;

/// The surface a ray meets first: how far along it, mm, which way it looks, to the eye, and the number of what it is of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    pub far: f64,
    pub normal: V3,
    pub of: u32,
}

/// Who knows where the surfaces are, in the map's frame, mm.
pub trait Sight: Send + Sync + Debug {
    /// The first surface along each of `rays`, unit vectors from `eye`; `seen` is emptied and gets one answer for each.
    fn look(&self, eye: V3, rays: &[V3], seen: &mut Vec<Option<Surface>>);
}

/// A point so far behind a surface, mm or this share of how far off it is, is hidden by it. In a real room those up to a hand's breadth behind one
/// are found as often as any others: neither the map nor the twin is better than that where one looks along a surface.
const HIDDEN: (f64, f64) = (120.0, 0.06);
/// So many points of the laser's line are asked for.
const LINE: usize = 160;
/// Points of the line whose surfaces look the same way to so many deg are on one wall; so many make one, and there are so many at most.
const WALL_DEG: f64 = 20.0;
const WALL: usize = 12;
const WALLS: usize = 3;
/// The line is told in so many pieces of the picture, each by so many points at least.
pub const PIECES: usize = 12;
const PIECE: usize = 3;

#[derive(Debug)]
pub struct Twin {
    sight: Arc<dyn Sight>,
    /// Points it has hidden are not looked for.
    pub helps: bool,
    /// Of this frame: how long it was asked, ns, and how many points it hid at last of all that are known in the picture.
    spent: AtomicU64,
    left_out: AtomicUsize,
}

/// The points looked for in a frame, against the twin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Points {
    pub looked: usize,
    pub not_found: usize,
    /// Behind a surface of the twin, and how many of those were found all the same.
    pub hidden: usize,
    pub hidden_found: usize,
    /// As far before its first surface as a hidden one is behind: the twin knows nothing there.
    pub before: usize,
    /// Of all known points in the picture, before any is looked for, those it hides: where it helps they are not looked for, else this
    /// is what it would have left out. More than `hidden`, for not all known points are looked for.
    pub left_out: usize,
    /// How long it was asked, ms.
    pub ms: f64,
}

/// A wall the laser's line runs over.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Wall {
    pub of: u32,
    /// To the camera.
    pub normal: V3,
    /// How far behind the twin's surface the laser has it, across it, mm, at the median: is it above zero, the camera is that much
    /// farther from the wall than its pose says, or the wall stands there, or the laser's plane is off. And half of them are how near to that.
    pub mm: f64,
    pub spread_mm: f64,
    pub points: usize,
    /// How far off it is by the laser, mm: what a pixel of the line is worth grows with the square of it.
    pub far_mm: f64,
}

/// The laser's line against the twin, at the pose the camera is believed to have.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Line {
    /// Asked for, and met by a surface.
    pub points: usize,
    pub seen: usize,
    /// How much nearer the laser has what it lights than the twin does, 1/m, in each piece of the picture along the line: what the laser's plane
    /// has wrong is the same there in every frame, whatever is seen. What the pose has wrong is not.
    pub along: [Option<f64>; PIECES],
    pub walls: Vec<Wall>,
    pub ms: f64,
}

impl Twin {
    pub fn new(sight: Arc<dyn Sight>, helps: bool) -> Twin {
        Twin { sight, helps, spent: AtomicU64::new(0), left_out: AtomicUsize::new(0) }
    }

    /// A new frame.
    pub(crate) fn begin(&self) {
        self.spent.store(0, Relaxed);
        self.left_out.store(0, Relaxed);
    }

    /// How far behind the first surface on its ray each point is, mm, and how far off it is itself; below zero it is before it.
    fn behind(&self, eye: V3, points: impl Iterator<Item = V3>) -> Vec<(f64, f64)> {
        let (far, rays): (Vec<f64>, Vec<V3>) = points
            .map(|x| {
                let d = sub(x, eye);
                let far = norm(d);
                (far, scale(d, 1.0 / far.max(1e-9)))
            })
            .unzip();
        let mut seen = Vec::with_capacity(rays.len());
        self.sight.look(eye, &rays, &mut seen);
        // where it has nothing a point is before that
        far.into_iter().zip(seen).map(|(far, s)| (s.map_or(f64::NEG_INFINITY, |s| far - s.far), far)).collect()
    }

    fn timed<T>(&self, f: impl FnOnce() -> T) -> T {
        let t = Instant::now();
        let got = f();
        self.spent.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        got
    }

    /// Of the points `idx` those that nothing hides from `pose`, which may be `doubt_mm` off. What is out of the picture stays in: it is
    /// not looked for anyway.
    pub(crate) fn open(&self, cam: &Camera, pose: &Pose, doubt_mm: f64, idx: &[usize], at: impl Fn(usize) -> V3) -> Vec<usize> {
        self.timed(|| {
            let half = [0.55 * cam.w as f64 / cam.k.fx, 0.55 * cam.h as f64 / cam.k.fy];
            let middle = [(0.5 * cam.w as f64 - cam.k.cx) / cam.k.fx, (0.5 * cam.h as f64 - cam.k.cy) / cam.k.fy];
            let ahead: Vec<bool> = idx
                .iter()
                .map(|&i| {
                    let y = pose.to_cam(at(i));
                    y[2] > 30.0 && (0..2).all(|k| (y[k] / y[2] - middle[k]).abs() < half[k])
                })
                .collect();
            let behind = self.behind(pose.camera_position(), idx.iter().zip(&ahead).filter(|(_, a)| **a).map(|(&i, _)| at(i)));
            let mut behind = behind.into_iter();
            let open: Vec<usize> = idx.iter().zip(ahead).filter(|(_, a)| !a || behind.next().is_none_or(|(b, far)| b < margin(far) + doubt_mm)).map(|(&i, _)| i).collect();
            self.left_out.store(idx.len() - open.len(), Relaxed);
            open
        })
    }

    /// The points looked for, each with whether it was found, seen from where the camera was found to be.
    pub(crate) fn points(&self, eye: V3, looked: &[(V3, bool)]) -> Points {
        let mut o = Points { looked: looked.len(), left_out: self.left_out.load(Relaxed), ..Points::default() };
        let behind = self.timed(|| self.behind(eye, looked.iter().map(|l| l.0)));
        for ((_, found), (b, far)) in looked.iter().zip(behind) {
            let hidden = b > margin(far);
            o.not_found += !found as usize;
            o.hidden += hidden as usize;
            o.hidden_found += (hidden && *found) as usize;
            o.before += (b < -margin(far)) as usize;
        }
        o.ms = self.spent.load(Relaxed) as f64 * 1e-6;
        o
    }

    /// The laser's line as the camera saw it at `pose`, moving by `motion`.
    pub fn line(&self, laser: &[Lit], pose: &Pose, motion: &Motion, cam: &Camera) -> Line {
        let t = Instant::now();
        let of: Vec<(V2, V3)> = laser
            .iter()
            .step_by(laser.len().div_ceil(LINE).max(1))
            .filter(|l| l.px.iter().chain(&l.x).all(|v| v.is_finite()) && l.x[2] > 30.0)
            .map(|l| (l.px, motion.of_row(l.x, l.px[1], cam.h)))
            .collect();
        let rays: Vec<V3> = of.iter().map(|(_, y)| scale(mat_t_vec(&pose.r, *y), 1.0 / norm(*y))).collect();
        let mut seen = Vec::with_capacity(rays.len());
        self.sight.look(pose.camera_position(), &rays, &mut seen);
        let met: Vec<(V2, f64, V3, Surface)> = of.iter().zip(&rays).zip(seen).filter_map(|(((px, y), ray), s)| Some((*px, norm(*y), *ray, s?))).collect();
        let mut o = Line { points: of.len(), seen: met.len(), ..Line::default() };
        // it runs across the picture or down it, as the laser sits on the phone
        let wide = |k: usize| met.iter().map(|m| m.0[k]).fold(f64::NEG_INFINITY, f64::max) - met.iter().map(|m| m.0[k]).fold(f64::INFINITY, f64::min);
        let (axis, long) = if wide(0) >= wide(1) { (0, cam.w) } else { (1, cam.h) };
        let mut pieces: [Vec<f64>; PIECES] = Default::default();
        for (px, far, _, s) in &met {
            let k = (px[axis] / long as f64 * PIECES as f64) as usize;
            pieces[k.min(PIECES - 1)].push(1000.0 / far - 1000.0 / s.far);
        }
        o.along = pieces.map(|mut p| (p.len() >= PIECE).then(|| median(&mut p)));
        // the walls, the one with the most points first
        let mut left: Vec<(V3, f64, u32, f64)> = met.iter().map(|(_, far, ray, s)| (s.normal, (far - s.far) * dot(s.normal, *ray).abs(), s.of, *far)).collect();
        let alike = WALL_DEG.to_radians().cos();
        while o.walls.len() < WALLS {
            let many = |n: V3| left.iter().filter(|l| dot(l.0, n) > alike).count();
            let Some((points, n)) = left.iter().map(|l| (many(l.0), l.0)).max_by_key(|m| m.0).filter(|m| m.0 >= WALL) else { break };
            let (on, rest): (Vec<_>, Vec<_>) = left.into_iter().partition(|l| dot(l.0, n) > alike);
            left = rest;
            let mut e: Vec<f64> = on.iter().map(|l| l.1).collect();
            let mm = median(&mut e);
            let spread_mm = median(&mut e.iter().map(|e| (e - mm).abs()).collect::<Vec<_>>());
            let most = on.iter().map(|l| (on.iter().filter(|q| q.2 == l.2).count(), l.2)).max_by_key(|m| m.0).expect("a wall has points").1;
            let normal = normalize(on.iter().fold([0.0; 3], |s, l| add(s, l.0))).unwrap_or(n);
            let far_mm = median(&mut on.iter().map(|l| l.3).collect::<Vec<_>>());
            o.walls.push(Wall { of: most, normal, mm, spread_mm, points, far_mm });
        }
        o.ms = t.elapsed().as_secs_f64() * 1e3;
        o
    }
}

fn margin(far: f64) -> f64 {
    HIDDEN.0.max(HIDDEN.1 * far)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::STILL;
    use scan_algo::geom::{IDENTITY, Intrinsics};

    /// A wall across the way at 1000 mm, and one to the right at x = 300.
    #[derive(Debug)]
    struct Corner;

    impl Sight for Corner {
        fn look(&self, eye: V3, rays: &[V3], seen: &mut Vec<Option<Surface>>) {
            seen.clear();
            seen.extend(rays.iter().map(|r| {
                let on = |a: usize, at: f64| Some((at - eye[a]) / r[a]).filter(|t| t.is_finite() && *t > 0.0).unwrap_or(f64::INFINITY);
                let (ahead, aside) = (on(2, 1000.0), on(0, 300.0));
                Some(if ahead < aside { Surface { far: ahead, normal: [0.0, 0.0, -1.0], of: 1 } } else { Surface { far: aside, normal: [-1.0, 0.0, 0.0], of: 2 } })
            }));
        }
    }

    fn camera() -> Camera {
        Camera::new(&Intrinsics { fx: 700.0, fy: 700.0, cx: 480.0, cy: 360.0, dist: [0.0; 5], width: 960.0, height: 720.0 }, 960, 720)
    }

    /// The laser's line over both walls, the camera in truth `off` from where its pose has it.
    fn line(off: V3) -> Line {
        let cam = camera();
        let laser: Vec<Lit> = (0..300)
            .map(|i| {
                let px = [60.0 + 2.8 * i as f64, 400.0];
                let z = cam.ray(px);
                let ray = normalize([z[0], z[1], 1.0]).unwrap();
                let mut seen = Vec::new();
                Corner.look(off, &[ray], &mut seen);
                Lit { px, x: scale(ray, seen[0].unwrap().far) }
            })
            .collect();
        Twin::new(Arc::new(Corner), false).line(&laser, &Pose { r: IDENTITY, t: [0.0; 3] }, &STILL, &cam)
    }

    #[test]
    fn the_line_tells_how_far_the_camera_is_from_each_wall() {
        let at_home = line([0.0; 3]);
        assert!(at_home.points == at_home.seen && at_home.along.iter().flatten().all(|v| v.abs() < 1e-9) && at_home.walls.iter().all(|w| w.mm.abs() < 1e-9), "{at_home:?}");
        // 20 mm back from the one and 12 nearer to the other than the pose says
        let l = line([12.0, 0.0, -20.0]);
        assert_eq!(l.walls.len(), 2, "{l:?}");
        for w in &l.walls {
            let right = if w.of == 1 { 20.0 } else { -12.0 };
            assert!((w.mm - right).abs() < 1.0 && w.spread_mm < 1.0 && w.far_mm > 300.0 && w.far_mm < 1400.0, "{l:?}");
        }
        assert!(l.along[1].unwrap() < -0.01 && l.along[PIECES - 2].unwrap() > 0.01, "{l:?}");
    }

    #[test]
    fn a_point_is_hidden_behind_a_wall_and_not_on_it() {
        let twin = Twin::new(Arc::new(Corner), true);
        let (cam, home) = (camera(), Pose { r: IDENTITY, t: [0.0; 3] });
        // on the wall, a little behind it, far behind it, before it, behind the other one, out of the picture
        let x = [[0.0, 0.0, 1000.0], [0.0, 10.0, 1040.0], [0.0, 0.0, 1300.0], [0.0, 0.0, 700.0], [600.0, 0.0, 900.0], [5000.0, 0.0, 900.0]];
        let all: Vec<usize> = (0..x.len()).collect();
        assert_eq!(twin.open(&cam, &home, 0.0, &all, |i| x[i]), [0, 1, 3, 5]);
        // from a place that is only roughly known less is
        assert_eq!(twin.open(&cam, &home, 250.0, &all, |i| x[i]), [0, 1, 2, 3, 5]);
        let p = twin.points([0.0; 3], &x[..5].iter().enumerate().map(|(i, x)| (*x, i % 2 == 0)).collect::<Vec<_>>());
        assert_eq!((p.looked, p.not_found, p.hidden, p.hidden_found, p.before, p.left_out), (5, 2, 2, 2, 1, 1));
    }

    #[test]
    fn nothing_to_see_is_no_trouble() {
        #[derive(Debug)]
        struct Nothing;
        impl Sight for Nothing {
            fn look(&self, _: V3, rays: &[V3], seen: &mut Vec<Option<Surface>>) {
                seen.clear();
                seen.resize(rays.len(), None);
            }
        }
        let (twin, cam, home) = (Twin::new(Arc::new(Nothing), true), camera(), Pose { r: IDENTITY, t: [0.0; 3] });
        assert_eq!(twin.open(&cam, &home, 0.0, &[0], |_| [0.0, 0.0, 500.0]), [0]);
        assert_eq!(twin.points([0.0; 3], &[([0.0, 0.0, 500.0], true)]).before, 1);
        let lit = |x: f64| Lit { px: [x, 360.0], x: [x - 480.0, 0.0, 700.0] };
        for laser in [vec![], vec![lit(480.0)], (0..500).map(|i| lit(i as f64)).collect(), vec![Lit { px: [f64::NAN; 2], x: [0.0, 0.0, 500.0] }]] {
            let l = twin.line(&laser, &home, &STILL, &cam);
            assert!(l.seen == 0 && l.walls.is_empty() && l.along.iter().all(Option::is_none), "{l:?}");
        }
    }
}
