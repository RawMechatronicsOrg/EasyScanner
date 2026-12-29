//! The fit against a simulated scan, whose truth is known: a box, half a
//! cylinder and a sphere's cap (or a plate alone) on the default board, swept
//! by hand from several sides, the camera and the laser as on a phone, the
//! corners' and the stripe's noise as measured there. The board's +Z points
//! up here, towards the camera.

use super::*;
use scan_algo::plane::Rng;

const F: f64 = 1103.0;
const W: f64 = 1440.0;
const H: f64 = 1080.0;
/// The laser sits this far beside the camera and meets its axis at [`CROSS`].
const BASE: f64 = 120.0;
const CROSS: f64 = 300.0;
const SKEW_S: f64 = 0.020;

fn laser() -> (V3, f64) {
    let l = CROSS.hypot(BASE);
    ([0.0, CROSS / l, -BASE / l], -CROSS * BASE / l)
}

struct Noise(Rng);

impl Noise {
    fn unit(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        (-2.0 * self.unit().max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }

    fn vec(&mut self, s: f64) -> V3 {
        [0; 3].map(|_| s * self.gauss())
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Part {
    Mixed,
    Plate,
}

const BOX: (V3, V3) = ([60.0, 80.0, 0.0], [135.0, 160.0, 45.0]);
/// x, radius, y from, y to; its axis lies on the board.
const CYLINDER: [f64; 4] = [195.0, 35.0, 70.0, 210.0];
const SPHERE: (V3, f64) = ([110.0, 205.0, 5.0], 32.0);
/// x and y from/to, height.
const PLATE: [f64; 3] = [64.0, 224.0, 20.0];

impl Part {
    /// The first thing a ray meets: its distance, and whether it is the part (else the board).
    fn cast(self, o: V3, d: V3) -> Option<(f64, bool)> {
        let mut best: Option<(f64, bool)> = (d[2] < 0.0).then(|| (-o[2] / d[2], false));
        let mut take = |t: f64, ok: bool| {
            if ok && t > 1e-6 && best.is_none_or(|b| t < b.0) {
                best = Some((t, true));
            }
        };
        if self == Part::Plate {
            let t = (PLATE[2] - o[2]) / d[2];
            let on = |a: usize| (PLATE[0]..=PLATE[1]).contains(&(o[a] + t * d[a]));
            take(t, on(0) && on(1));
            return best;
        }
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for a in 0..3 {
            let (p, q) = ((BOX.0[a] - o[a]) / d[a], (BOX.1[a] - o[a]) / d[a]);
            (lo, hi) = (lo.max(p.min(q)), hi.min(p.max(q)));
        }
        take(lo, hi > lo);
        let [cx, r, y0, y1] = CYLINDER;
        let (a, b, c) = (d[0] * d[0] + d[2] * d[2], (o[0] - cx) * d[0] + o[2] * d[2], (o[0] - cx).powi(2) + o[2] * o[2] - r * r);
        let disc = b * b - a * c;
        let t = (-b - disc.max(0.0).sqrt()) / a;
        take(t, disc > 0.0 && (y0..=y1).contains(&(o[1] + t * d[1])) && o[2] + t * d[2] > 0.0);
        let q = sub(o, SPHERE.0);
        let (a, b, c) = (dot(d, d), dot(q, d), dot(q, q) - SPHERE.1 * SPHERE.1);
        let disc = b * b - a * c;
        let t = (-b - disc.max(0.0).sqrt()) / a;
        take(t, disc > 0.0 && o[2] + t * d[2] > 0.0);
        best
    }

    /// How far off the part's surface a point is.
    fn off(self, p: V3) -> f64 {
        if self == Part::Plate {
            return p[2] - PLATE[2];
        }
        let q = [0, 1, 2].map(|a| (p[a] - 0.5 * (BOX.0[a] + BOX.1[a])).abs() - 0.5 * (BOX.1[a] - BOX.0[a]));
        let to_box = norm(q.map(|v| v.max(0.0))) + q[0].max(q[1]).max(q[2]).min(0.0);
        let to_cylinder = (p[0] - CYLINDER[0]).hypot(p[2]) - CYLINDER[1];
        to_box.min(to_cylinder).min(norm(sub(p, SPHERE.0)) - SPHERE.1)
    }
}

/// A sweep of a hand: straight, with its tremor.
struct Pass {
    r: M3,
    c: V3,
    along: V3,
    tremor: Vec<(f64, f64, V3, V3)>,
}

impl Pass {
    fn new(n: &mut Noise, azimuth_deg: f64, speed: f64) -> Pass {
        let (az, el) = ((azimuth_deg + 3.0 * n.gauss()).to_radians(), (55.0 + 3.0 * n.gauss()).to_radians());
        let out = [az.cos(), az.sin(), 0.0];
        let z = scale(add(scale(out, el.cos()), [0.0, 0.0, el.sin()]), -1.0);
        let x = normalize(cross(z, [0.0, 0.0, 1.0])).unwrap();
        let y = cross(z, x);
        // camera → board, the axes as columns
        let r = mat_mul(&transpose(&[x, y, z]), &rodrigues([0.0, 0.0, 0.09 * n.gauss()]));
        let c = sub([144.0, 144.0, 20.0], scale(z, 330.0 + 10.0 * n.gauss()));
        let tremor = (0..4).map(|_| (0.3 + 3.0 * n.unit(), std::f64::consts::TAU * n.unit(), n.vec(0.75), n.vec(0.005))).collect();
        Pass { r, c, along: scale(out, speed), tremor }
    }

    /// Board → camera at `t` s after the middle of the sweep.
    fn pose(&self, t: f64) -> Pose {
        let (mut c, mut w) = (add(self.c, scale(self.along, t)), [0.0; 3]);
        for &(f, phase, dc, dw) in &self.tremor {
            let s = (std::f64::consts::TAU * f * t + phase).sin();
            (c, w) = (add(c, scale(dc, s)), add(w, scale(dw, s)));
        }
        let r = transpose(&mat_mul(&self.r, &rodrigues(w)));
        Pose { r, t: scale(mat_vec(&r, c), -1.0) }
    }
}

pub(crate) struct Scan {
    part: Part,
    pub(crate) shots: Vec<Arc<Shot>>,
    truth: Vec<(Pose, Motion)>,
}

#[derive(Clone, Copy)]
pub(crate) struct How {
    part: Part,
    passes: &'static [f64],
    speed: f64,
    gyro: bool,
    /// What the scanner believes of the laser plane: turned (deg) and shifted (mm).
    laser_off: (f64, f64),
}

pub(crate) const FOUR: How = How { part: Part::Mixed, passes: &[0.0, 30.0, 90.0, 200.0], speed: 35.0, gyro: true, laser_off: (0.0, 0.0) };

fn pixel(p: V3) -> [f64; 2] {
    [F * p[0] / p[2], F * p[1] / p[2]]
}

pub(crate) fn simulate(seed: u64, how: How) -> Scan {
    let mut n = Noise(Rng::new(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(seed + 1)));
    let believed = {
        let (l, d) = laser();
        (normalize(add(l, scale([0.8, 0.0, 0.6], how.laser_off.0.to_radians()))).unwrap(), d + how.laser_off.1)
    };
    // the corners' noise: half white, half remembered for a second
    let keep = (-1.0f64 / 30.0).exp();
    let mut slow = vec![[0.0f64; 2]; 49];
    let bias = n.vec(0.02f64.to_radians());
    let (mut shots, mut poses): (Vec<Arc<Shot>>, Vec<(Pose, Motion)>) = (Vec::new(), Vec::new());
    let mut t_ns = 0i64;
    for &az in how.passes {
        let pass = Pass::new(&mut n, az, how.speed);
        let half = 100.0 / how.speed;
        t_ns += 2_000_000_000;
        let mut before: Option<Pose> = None;
        for i in 0..(60.0 * half) as usize {
            let t = i as f64 / 30.0 - half;
            t_ns += 33_333_333;
            for s in slow.iter_mut() {
                *s = s.map(|v| keep * v + (1.0 - keep * keep).sqrt() * 0.4 * n.gauss());
            }
            // image row y (from the middle) is seen skew·y/H after the frame's moment
            let seen = |look: &dyn Fn(&Pose) -> Option<V3>| -> Option<(V3, f64)> {
                let mut dt = 0.0;
                for _ in 0..4 {
                    let v = pixel(look(&pass.pose(t + dt))?)[1];
                    dt = SKEW_S * v / H;
                }
                Some((look(&pass.pose(t + dt))?, dt))
            };
            let mut corners = Vec::new();
            for k in 0..49 {
                let x = [36.0 * (1 + k / 7) as f64, 36.0 * (1 + k % 7) as f64, 0.0];
                let Some((p, dt)) = seen(&|pose| Some(pose.to_cam(x))) else { continue };
                let q = pixel(p);
                let c = pass.pose(t + dt).camera_position();
                let hidden = how.part.cast(c, sub(x, c)).is_some_and(|(s, _)| s < 0.999);
                if hidden || q[0].abs() > W / 2.0 - 12.0 || q[1].abs() > H / 2.0 - 12.0 {
                    continue;
                }
                let m = [0, 1].map(|a| ((q[a] + slow[k][a] + 0.4 * n.gauss()) / F) as f32);
                corners.push(Corner { x: x.map(|v| v as f32), m, dt_s: dt as f32 });
            }
            if corners.len() < 12 {
                before = None;
                continue;
            }
            // the stripe: the first surface each of the laser's rays meets, where the camera sees it too
            let l = CROSS.hypot(BASE);
            let mut points = Vec::new();
            let mut wave = 0.0;
            for a in 0..380 {
                let fan = (-34.0 + 68.0 * a as f64 / 379.0f64).to_radians();
                let dir = [fan.sin(), fan.cos() * BASE / l, fan.cos() * CROSS / l];
                let look = |pose: &Pose| {
                    let (o, d) = (pose.to_board([0.0, -BASE, 0.0]), mat_t_vec(&pose.r, dir));
                    let (s, part) = how.part.cast(o, d)?;
                    let x = add(o, scale(d, s));
                    let c = pose.camera_position();
                    let clear = how.part.cast(c, sub(x, c)).is_some_and(|(s, _)| s > 1.0 - 1e-4);
                    (part && clear && x[2] > 3.0).then(|| pose.to_cam(x))
                };
                wave = 0.85 * wave + 0.527 * n.gauss();
                let Some((p, dt)) = seen(&look) else { continue };
                let q = pixel(p);
                if q[0].abs() > W / 2.0 || q[1].abs() > H / 2.0 {
                    continue;
                }
                let ray = [q[0] / F, (q[1] + 0.15 * n.gauss() + 0.10 * wave) / F, 1.0];
                let x = scale(ray, believed.1 / dot(believed.0, ray));
                points.push(StripePoint { x: x.map(|v| v as f32), dt_s: dt as f32, rgb: [200, 40, 40] });
            }
            let truth = pass.pose(t);
            let turned = before.map(|b| {
                let turn = log(&mat_mul(&b.r, &transpose(&truth.r)));
                rodrigues(add(turn, add(scale(bias, 1.0 / 30.0), n.vec(0.01f64.to_radians()))))
            });
            let h = 0.01;
            let motion = Motion::between(&pass.pose(t - h), &pass.pose(t + h), 2.0 * h).unwrap();
            poses.push((truth, motion));
            before = Some(truth);
            let mut shot = Shot {
                ts_ns: t_ns,
                t_ns,
                pose: truth,
                f: F,
                corners,
                sigma_mm: None,
                omega: how.gyro.then_some(motion.omega),
                turn: turned.filter(|_| how.gyro),
                plane: believed,
                points,
            };
            // the engine's pose: the corners', taken as seen at one moment
            shot.pose = from_corners(&shot, &truth, None).0;
            shots.push(Arc::new(shot));
        }
    }
    Scan { part: how.part, shots, truth: poses }
}

impl Scan {
    /// The points as `fit` places them: rms off the true surface, and the
    /// same after the best move of the whole (the part's own shape).
    fn off(&self, fit: &Fit) -> (f64, f64) {
        let pts: Vec<V3> = self.shots.iter().enumerate().flat_map(|(i, s)| fit.place(i, s).collect::<Vec<_>>()).collect();
        let rms = |p: &Pose| {
            let of = |x: &V3| self.part.off(p.to_board(*x)).clamp(-3.0, 3.0).powi(2);
            (pts.iter().map(of).sum::<f64>() / pts.len() as f64).sqrt()
        };
        let mut p = Pose { r: scan_algo::geom::IDENTITY, t: [0.0; 3] };
        let as_is = rms(&p);
        // the best move: a few Gauss–Newton steps on the distance itself
        for _ in 0..6 {
            let mut a = Band::new(6);
            let mut b = vec![0.0; 6];
            for x in pts.iter().step_by(7) {
                let q = p.to_board(*x);
                let e = self.part.off(q);
                if e.abs() > 2.0 {
                    continue;
                }
                let g = [0, 1, 2].map(|k| {
                    let mut d = [0.0; 3];
                    d[k] = 1e-4;
                    (self.part.off(add(q, d)) - self.part.off(sub(q, d))) / 2e-4
                });
                let t = cross(sub(q, [144.0, 144.0, 20.0]), g);
                a.equation(0, &[t[0], t[1], t[2], g[0], g[1], g[2]], -e, &mut b);
            }
            (0..6).for_each(|i| a.a[i][0] += 1e-6 * pts.len() as f64);
            a.cholesky().unwrap().solve(&mut b);
            // to_board of a pose whose board moves: the points move by (w, v)
            let inverse = Pose { r: transpose(&p.r), t: p.camera_position() };
            let turn = rodrigues([b[0], b[1], b[2]]);
            let about = [144.0, 144.0, 20.0];
            let r = mat_mul(&turn, &inverse.r);
            let t = add(add(mat_vec(&turn, sub(inverse.t, about)), about), [b[3], b[4], b[5]]);
            p = Pose { r: transpose(&r), t: scale(mat_t_vec(&r, t), -1.0) };
        }
        (as_is, rms(&p))
    }
}

/// The frames each by its own corners, with the shutter: the best without the fit.
fn alone(s: &Scan) -> Fit {
    let (poses, rolling) = on_their_own(&s.shots);
    let motions = if rolling { motions(&s.shots, &poses) } else { vec![Motion::default(); poses.len()] };
    Fit { poses, motions, plane: None, report: Report::default() }
}

/// The frames where they were: what the stripe's own noise and the laser plane leave.
fn truly(s: &Scan) -> Fit {
    Fit { poses: s.truth.iter().map(|t| t.0).collect(), motions: s.truth.iter().map(|t| t.1).collect(), plane: None, report: Report::default() }
}

const SEEDS: u64 = 4;

/// `f` of a few scans, side by side: the mean of each of its numbers.
fn mean<const N: usize>(how: How, f: impl Fn(&Scan) -> [f64; N] + Sync) -> [f64; N] {
    let v: Vec<[f64; N]> = (0..SEEDS).into_par_iter().map(|seed| f(&simulate(seed, how))).collect();
    std::array::from_fn(|i| v.iter().map(|x| x[i]).sum::<f64>() / SEEDS as f64)
}

const LASER_FIXED: Options = Options { laser_plane: false };
const LASER_FREE: Options = Options { laser_plane: true };

#[test]
fn the_fit_leaves_only_the_stripes_own_noise() {
    let cases = [
        ("mixed, 4 passes", FOUR),
        ("mixed, 4 passes, no gyroscope", How { gyro: false, ..FOUR }),
        ("mixed, 2 passes", How { passes: &[0.0, 30.0], ..FOUR }),
        ("mixed, 4 passes at 100 mm/s", How { speed: 100.0, ..FOUR }),
        ("plate, 4 passes", How { part: Part::Plate, ..FOUR }),
    ];
    for (name, how) in cases {
        let [engine, own, fitted, truth, before, after] = mean(how, |s| {
            let f = fit(&s.shots, None, &LASER_FIXED);
            let r = &f.report;
            let shape = |f: &Fit| s.off(f).1;
            [shape(&as_solved(&s.shots)), shape(&alone(s)), shape(&f), shape(&truly(s)), r.visits_apart_before_mm.unwrap(), r.visits_apart_after_mm.unwrap()]
        });
        eprintln!("{name:<30} shape, mm: engine {engine:.3}, corners alone {own:.3}, fitted {fitted:.3}, true poses {truth:.3}; visits {before:.3} -> {after:.3}");
        assert!(fitted < 1.08 * truth, "{name}: {fitted:.3} mm, the true poses {truth:.3}");
        assert!(fitted < 0.65 * engine && fitted < 0.85 * own, "{name}: {fitted:.3} mm, the engine {engine:.3}, the corners {own:.3}");
        assert!(after < 0.5 * before, "{name}: visits {before:.3} -> {after:.3}");
    }
}

/// The passes agree with a laser plane that is off, too: only the surface
/// tells. Freed, the plane is found on a part with faces of every kind, and
/// is not freed on a flat one.
#[test]
fn a_laser_plane_that_is_off_is_found_only_where_the_part_shows_it() {
    let off = How { laser_off: (0.3, 0.5), ..FOUR };
    let [fixed, fixed_visits, free, turned] = mean(off, |s| {
        let (a, b) = (fit(&s.shots, None, &LASER_FIXED), fit(&s.shots, None, &LASER_FREE));
        [s.off(&a).0, a.report.visits_apart_after_mm.unwrap(), s.off(&b).0, b.report.laser_plane_moved.expect("freed").0]
    });
    eprintln!("laser plane 0.3 deg, 0.5 mm off: surface {fixed:.3} mm fixed (visits {fixed_visits:.3}), {free:.3} freed, turned {turned:.2} deg");
    assert!(fixed > 0.5 && free < 0.16 && (0.2..0.4).contains(&turned));
    // a plane that is right loses little by being freed
    let [fixed, free] = mean(FOUR, |s| [LASER_FIXED, LASER_FREE].map(|o| s.off(&fit(&s.shots, None, &o)).0));
    assert!(free < fixed + 0.02, "{free:.3} freed, {fixed:.3} fixed");
    let plate = fit(&simulate(1, How { part: Part::Plate, ..off }).shots, None, &LASER_FREE);
    assert!(plate.plane.is_none() && plate.report.laser_plane_moved.is_none() && plate.report.facing < MIN_FACING, "{:?}", plate.report);
}

/// What there is to judge a real scan by, where no truth is known: the
/// pieces kept back lie nearer to a better surface.
#[test]
fn pieces_kept_back_tell_the_better_surface() {
    for (name, how) in [("4 passes", FOUR), ("at 100 mm/s", How { speed: 100.0, ..FOUR }), ("plate", How { part: Part::Plate, ..FOUR })] {
        let [before, after] = mean(how, |s| held_out(&s.shots, &LASER_FIXED).expect("enough shared").into());
        eprintln!("{name}: kept back {before:.3} -> {after:.3} mm");
        assert!(after < 0.95 * before, "{name}: {before:.3} -> {after:.3}");
    }
    let [fixed, free] = mean(How { laser_off: (0.3, 0.5), ..FOUR }, |s| [LASER_FIXED, LASER_FREE].map(|o| held_out(&s.shots, &o).unwrap().1));
    eprintln!("laser plane off: kept back {fixed:.3} fixed, {free:.3} freed");
    assert!(free < 0.5 * fixed, "{free:.3} freed, {fixed:.3} fixed");
}

#[test]
fn a_fit_goes_on_from_an_earlier_one_and_never_depends_on_the_threads() {
    let s = simulate(3, FOUR);
    let half = fit(&s.shots[..400], None, &LASER_FIXED);
    let on = fit(&s.shots, Some(&half), &LASER_FIXED);
    let whole = fit(&s.shots, None, &LASER_FIXED);
    let (a, b) = (s.off(&on).0, s.off(&whole).0);
    eprintln!("on from 400 frames: {a:.3} mm in {:.0} ms, from the start {b:.3} mm in {:.0} ms", on.report.ms, whole.report.ms);
    assert!(a < 1.05 * b && on.report.steps == WARM_STEPS);
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| fit(&s.shots, None, &LASER_FIXED));
    assert!(one.poses.iter().zip(&whole.poses).all(|(p, q)| p.t == q.t && p.r == q.r), "another number of threads, another answer");
}

/// A shutter reported the wrong way round explains the corners worse, and is left out.
#[test]
fn a_shutter_that_does_not_fit_is_not_used() {
    let mut s = simulate(0, How { speed: 100.0, ..FOUR });
    assert!(fit(&s.shots, None, &LASER_FIXED).report.rolling_shutter);
    for shot in &mut s.shots {
        let shot = Arc::make_mut(shot);
        shot.corners.iter_mut().for_each(|c| c.dt_s = -c.dt_s);
        shot.points.iter_mut().for_each(|p| p.dt_s = -p.dt_s);
    }
    assert!(!fit(&s.shots, None, &LASER_FIXED).report.rolling_shutter);
}

/// Little, odd or no data: an answer for every shot, finite, and where
/// nothing is known the engine's.
#[test]
fn whatever_is_missing_every_frame_keeps_a_pose() {
    let whole = simulate(5, How { passes: &[0.0, 90.0], ..FOUR });
    let sound = |f: &Fit, n: usize| {
        assert_eq!((f.poses.len(), f.motions.len()), (n, n));
        assert!(f.poses.iter().all(|p| p.t.iter().chain(p.r.iter().flatten()).all(|v| v.is_finite())));
    };
    for n in [0, 1, 2, 5] {
        sound(&fit(&whole.shots[..n], None, &LASER_FREE), n);
        assert!(held_out(&whole.shots[..n], &LASER_FREE).is_none());
    }
    let change = |f: &dyn Fn(usize, &mut Shot)| -> Vec<Arc<Shot>> {
        let mut v = whole.shots.clone();
        v.iter_mut().enumerate().for_each(|(i, s)| f(i, Arc::make_mut(s)));
        v
    };
    // no stripes: each frame by its corners, the gyroscope and the hand
    let f = fit(&change(&|_, s| s.points.clear()), None, &LASER_FREE);
    sound(&f, whole.shots.len());
    assert_eq!(f.report.cells, 0);
    // poses of the ring markers, no corners: the stripes still bring them together
    let f = fit(&change(&|_, s| (s.corners, s.sigma_mm) = (Vec::new(), Some(0.4))), None, &LASER_FIXED);
    sound(&f, whole.shots.len());
    let (engine, fitted) = (whole.off(&as_solved(&whole.shots)).1, whole.off(&f).1);
    assert!(fitted < 0.8 * engine, "{fitted:.3} mm, the engine {engine:.3}");
    // one frame far off, and one with corners in the wrong places
    let f = fit(
        &change(&|i, s| match i {
            100 => s.pose = moved(&s.pose, [0.0, 0.05, 0.0], [8.0, 0.0, 5.0], [144.0, 144.0, 0.0]),
            200 => s.corners.iter_mut().step_by(5).for_each(|c| c.m[0] += 0.02),
            _ => {}
        }),
        None,
        &LASER_FIXED,
    );
    sound(&f, whole.shots.len());
    let clean = whole.off(&fit(&whole.shots, None, &LASER_FIXED)).1;
    assert!(whole.off(&f).1 < 1.05 * clean, "{:.3} mm, {clean:.3} without them", whole.off(&f).1);
    // frames at one moment, and going back in time
    sound(&fit(&change(&|i, s| s.t_ns = if i % 3 == 0 { 5 } else { -(i as i64) }), None, &LASER_FIXED), whole.shots.len());
}
