//! The fit of a scan by two phones on one mount, against the same scan by one of them. What they see is [`crate::rig::scene`]'s:
//! every flash lights both, and the truth is known.

use super::*;
use crate::rig::scene::{Bench, LAYOUTS, Layout, Look as Seen, Part, Rand, Sweep, TARGET};
use crate::rig::{A, B, Rig, Told};
use easyscanner_track::tracker::How;
use scan_algo::geom::ray_plane;

const FLASH_NS: i64 = 66_666_667;

pub(crate) struct Scan {
    pub bench: Bench,
    pub shots: Vec<Both>,
    pub truth: Vec<Pose>,
}

/// How a scan is made.
#[derive(Clone, Copy)]
pub(crate) struct Made {
    pub layout: Layout,
    pub passes: &'static [f64],
    /// How far the plane both believe in is from the one there is: turned, deg, and shifted, mm.
    pub laser_off: (f64, f64),
    pub speed: f64,
}

pub(crate) const FOUR: Made = Made { layout: Layout::Upright, passes: &[0.0, 50.0, 110.0, 200.0], laser_off: (0.0, 0.0), speed: 45.0 };

/// What a camera saw, as a shot holds it: some 400 points of the part and the corners, these with their noise.
pub(crate) fn taken(bench: &Bench, eye: usize, seen: &Seen, plane: (V3, f64), slow: &[[f64; 2]], r: &mut Rand) -> Look {
    let k = &bench.k[eye];
    let on: Vec<[f64; 2]> = seen.line.iter().filter(|p| p.1).map(|p| p.0).collect();
    let points = on.iter().step_by(on.len().div_ceil(400).max(1)).filter_map(|p| ray_plane(k.ray(p[0], p[1]), plane.0, plane.1));
    let corners = seen.corners.iter().map(|(x, q)| {
        let i = ((x[1] / 36.0 - 1.0) * 7.0 + x[0] / 36.0 - 1.0).round() as usize;
        let [u, v] = k.undistort(q[0] + slow[i][0] + 0.4 * r.gauss(), q[1] + slow[i][1] + 0.4 * r.gauss());
        Corner { x: x.map(|v| v as f32), m: [u as f32, v as f32], dt_s: 0.0 }
    });
    Look { f: 0.5 * (k.fx + k.fy), plane, corners: corners.collect(), points: points.map(|x| StripePoint { x: x.map(|v| v as f32), dt_s: 0.0, rgb: [200, 40, 40] }).collect() }
}

pub(crate) fn simulate(seed: u64, how: Made) -> Scan {
    let bench = Bench::new(how.layout, Part::Mixed);
    let rig = bench.rig();
    let mut r = Rand::new(seed);
    let believed = bench.clone().laser_moved([0.8, 0.0, 0.6].map(|v| v * how.laser_off.0.to_radians()), scale(bench.plane.0, how.laser_off.1)).plane;
    let planes = [believed, carried(&bench.b_in_a, believed)];
    let keep = (-1.0f64 / 15.0).exp();
    let mut slow = [vec![[0.0f64; 2]; 49], vec![[0.0f64; 2]; 49]];
    let (mut shots, mut truth) = (Vec::new(), Vec::new());
    let mut t_ns = 0;
    for &az in how.passes {
        let sweep = Sweep::new(&bench, &mut r, az, how.speed);
        let half = 95.0 / how.speed;
        t_ns += 2_000_000_000;
        let mut before: Option<Pose> = None;
        for i in 0..(30.0 * half) as i64 {
            t_ns += FLASH_NS;
            let pose = sweep.pose(i as f64 / 15.0 - half);
            slow.iter_mut().flatten().for_each(|s| *s = s.map(|v| keep * v + (1.0 - keep * keep).sqrt() * 0.4 * r.gauss()));
            let seen = bench.flash(&pose, &mut r);
            let [a, b] = [A, B].map(|e| taken(&bench, e, &seen[e], planes[e], &slow[e], &mut r));
            let turn = before.replace(pose).map(|b| mat_mul(&mat_mul(&b.r, &transpose(&pose.r)), &rodrigues(r.vec(0.014f64.to_radians()))));
            shots.push(moment(&rig, t_ns, [a, b], &pose, turn));
            truth.push(pose);
        }
    }
    Scan { bench, shots, truth }
}

/// The moment of what both saw, its pose from each one's own corners.
fn moment(rig: &Rig, t_ns: i64, [a, b]: [Look; 2], near: &Pose, turn: Option<M3>) -> Both {
    let alone = |l: &Look, pose: Pose| Shot { ts_ns: t_ns, t_ns, pose, f: l.f, corners: l.corners.clone(), sigma_mm: Some(0.4), omega: None, turn, plane: l.plane, points: l.points.clone() };
    let told = [(A, &a), (B, &b)].map(|(e, l)| {
        let s = alone(l, rig.eye_of(e, near));
        (s.corners.len() >= 12).then(|| Told { pose: from_corners(&s, &s.pose, None).0, sigma_mm: 0.4, how: How::Board })
    });
    let one = rig.fuse(told, TARGET, |_| None).one.expect("one of them sees the board");
    let shot = Shot { sigma_mm: Some(one.off_mm), ..alone(&a, one.pose) };
    Both { shot: Arc::new(shot), second: Some(Arc::new(b)), at: Arc::new(*rig.b_in_a()), ts: [Some(t_ns); 2], by_map: false }
}

impl Scan {
    /// The scan as phone a alone made it.
    pub fn of_a(&self) -> Vec<Arc<Shot>> {
        let own = |m: &Both| {
            let mut s = (*m.shot).clone();
            s.pose = from_corners(&s, &s.pose, None).0;
            Arc::new(s)
        };
        self.shots.iter().map(own).collect()
    }

    /// Where the points come to lie: how far off the surface, rms, mm.
    pub fn off<M: Moment>(&self, shots: &[M], fit: &Fit) -> f64 {
        let mut off = Vec::new();
        for (i, m) in shots.iter().enumerate() {
            off.extend(fit.place(i, m.shot()).map(|p| self.bench.part.off(p)));
            if let Some((l, at)) = m.second() {
                off.extend(fit.place_second(i, l, at).map(|p| self.bench.part.off(p)));
            }
        }
        (off.iter().map(|v| v.clamp(-3.0, 3.0).powi(2)).sum::<f64>() / off.len() as f64).sqrt()
    }

    fn truly(&self) -> Fit {
        Fit { poses: self.truth.clone(), motions: vec![Motion::default(); self.truth.len()], plane: None, report: Report::default() }
    }

    /// How far the poses put what is scanned from where it is, rms, mm.
    fn poses_off(&self, fit: &Fit) -> f64 {
        let of = |(p, q): (&Pose, &Pose)| norm(sub(p.to_board(q.to_cam(TARGET)), TARGET)).powi(2);
        (fit.poses.iter().zip(&self.truth).map(of).sum::<f64>() / self.truth.len() as f64).sqrt()
    }
}

const SEEDS: u64 = 3;

fn mean<const N: usize>(how: Made, f: impl Fn(&Scan) -> [f64; N] + Sync) -> [f64; N] {
    let v: Vec<[f64; N]> = (0..SEEDS).into_par_iter().map(|seed| f(&simulate(seed, how))).collect();
    std::array::from_fn(|i| v.iter().map(|x| x[i]).sum::<f64>() / SEEDS as f64)
}

const FIXED: Options = Options { laser_plane: false };
const FREE: Options = Options { laser_plane: true };

#[test]
fn two_phones_fit_better_than_one_of_them() {
    for how in LAYOUTS.map(|layout| Made { layout, ..FOUR }) {
        let [told, both_told, one, two, off, truth, cells_one, cells_two] = mean(how, |s| {
            let a = s.of_a();
            let (f, g) = (fit(&a, None, &FIXED), fit(&s.shots, None, &FIXED));
            [
                s.poses_off(&as_solved(&a)),
                s.poses_off(&as_solved(&s.shots)),
                s.poses_off(&f),
                s.poses_off(&g),
                s.off(&s.shots, &g),
                s.off(&s.shots, &s.truly()),
                f.report.cells as f64,
                g.report.cells as f64,
            ]
        });
        eprintln!("{:?}: the object off by the poses, mm: a's {told:.3}, fitted {one:.3}; both's {both_told:.3}, fitted {two:.3}; points off the surface {off:.3}, by the true poses {truth:.3}; cells {cells_one:.0} -> {cells_two:.0}", how.layout);
        assert!(both_told < 0.85 * told && two < 0.8 * one && two < 0.8 * both_told, "{told:.3} {both_told:.3} {one:.3} {two:.3}");
        // the stripe's own noise is most of what is left of the points
        assert!(off < 1.03 * truth && cells_two > 1.08 * cells_one, "{off:.3} {truth:.3} {cells_two} {cells_one}");
    }
}

/// One plane for both: freed, it is found, and b's points go along b's own rays to it.
#[test]
fn the_laser_plane_of_both_is_found_again() {
    // off by more than a calibration ever is: at 420 mm, where the light meets the line of sight at 12 deg, a tenth of a deg is 3 mm
    let how = Made { laser_off: (0.08, 0.1), ..FOUR };
    let [fixed, free, truth, turned] = mean(how, |s| {
        let (a, b) = (fit(&s.shots, None, &FIXED), fit(&s.shots, None, &FREE));
        let found = b.plane.expect("freed");
        [s.off(&s.shots, &a), s.off(&s.shots, &b), s.off(&s.shots, &Fit { plane: Some(s.bench.plane), ..s.truly() }), dot(found.0, s.bench.plane.0).min(1.0).acos().to_degrees()]
    });
    eprintln!("laser plane 0.08 deg, 0.1 mm off: surface {fixed:.3} mm fixed, {free:.3} freed, {truth:.3} at best; {turned:.3} deg from the true one");
    assert!(free < 0.5 * fixed && free < 1.25 * truth && turned < 0.03);
    // the two do not lie on one plane: it is not freed
    let mut s = simulate(1, how);
    let second = s.shots[7].second.as_mut().unwrap();
    Arc::make_mut(second).plane.1 += 0.1;
    assert!(one_plane(&s.shots).is_none() && fit(&s.shots, None, &FREE).plane.is_none());
}

/// A moment of two cameras whose second one saw nothing is fitted as the lone shot it is. Both go through the code as it is now: this
/// does not say that a phone alone is fitted as it was before there were two. That was compared once, the poses and the written clouds
/// bit by bit with those of the code before.
#[test]
fn an_absent_second_camera_changes_nothing() {
    let s = simulate(2, Made { passes: &[0.0, 110.0], ..FOUR });
    let a = s.of_a();
    let same: Vec<Both> = s.shots.iter().zip(&a).map(|(m, a)| Both { shot: a.clone(), second: None, ..m.clone() }).collect();
    for o in [FIXED, FREE] {
        let (f, g) = (fit(&a, None, &o), fit(&same, None, &o));
        assert!(f.poses.iter().zip(&g.poses).all(|(p, q)| p.r == q.r && p.t == q.t) && f.plane == g.plane);
        assert_eq!(held_out(&a, &o), held_out(&same, &o));
    }
    // nor does it depend on the threads with both
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| fit(&s.shots, None, &FREE));
    assert!(one.poses.iter().zip(&fit(&s.shots, None, &FREE).poses).all(|(p, q)| p.t == q.t && p.r == q.r));
}

/// Either phone may miss a flash, see no board, or go by its map: every moment has a pose, and the good ones stay good.
#[test]
fn a_phone_that_misses_flashes_or_goes_by_its_map_is_fitted_with_the_other() {
    let s = simulate(4, Made { passes: &[0.0, 50.0, 200.0], ..FOUR });
    let whole = s.off(&s.shots, &fit(&s.shots, None, &FIXED));
    let empty = |m: &mut Both| {
        let shot = Arc::make_mut(&mut m.shot);
        (shot.corners, shot.points) = (Vec::new(), Vec::new());
    };
    let change = |f: &dyn Fn(usize, &mut Both)| {
        let mut v = s.shots.clone();
        v.iter_mut().enumerate().for_each(|(i, m)| f(i, m));
        v
    };
    let blind_a = |m: &mut Both| Arc::make_mut(&mut m.shot).corners.clear();
    let cases: [(&str, Vec<Both>, f64); 4] = [
        ("a misses every third, b every fifth", change(&|i, m| if i % 3 == 0 { empty(m) } else if i % 5 == 0 { m.second = None }), 1.1),
        ("a never sees the board", change(&|_, m| blind_a(m)), 1.2),
        ("a goes by its map", change(&|_, m| {
            blind_a(m);
            m.by_map = true;
        }), 1.2),
        ("neither sees it", change(&|_, m| {
            blind_a(m);
            Arc::make_mut(m.second.as_mut().unwrap()).corners.clear();
        }), 1.5),
    ];
    for (name, shots, most) in cases {
        let f = fit(&shots, None, &FIXED);
        let off = s.off(&shots, &f);
        eprintln!("{name}: {off:.3} mm, {whole:.3} with all; told {:.3}", s.off(&shots, &as_solved(&shots)));
        assert!(f.poses.len() == shots.len() && off < most * whole, "{name}: {off:.3} mm, {whole:.3} with all");
    }
    // nothing seen at all by either: it stays about where it was told to be
    let shots = change(&|i, m| {
        if i == 50 {
            empty(m);
            m.second = None;
        }
    });
    let f = fit(&shots, None, &FIXED);
    assert!(norm(sub(f.poses[50].camera_position(), s.truth[50].camera_position())) < 3.0);
}
