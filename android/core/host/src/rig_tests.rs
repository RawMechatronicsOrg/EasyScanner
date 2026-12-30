//! The conventions of `pair.json`, and one pose from two against one phone's.

use super::scene::{Bench, LAYOUTS, Layout, Part, Rand, TARGET, off_by};
use super::*;
use easyscanner_track::geom::{Camera, STILL, solve_pose};
use scan_algo::geom::{dot, ray_plane, rodrigues};
use serde_json::json;

fn file() -> serde_json::Value {
    json!({"schema": "easyscanner.pair.v1", "made_utc": "2026-12-30T12:00:00Z",
        "b_in_a": {"r": [[1, 0, 0], [0, 0.8, 0.6], [0, -0.6, 0.8]], "t_mm": [0, -160, 0]},
        "sure": {"turn_deg": 0.01, "shift_mm": 0.05}, "baseline_mm": 160.0,
        "laser": {"n": [0, -2, 0], "d": 160.0, "rms_mm": 0.1, "apart_deg": 0.02, "apart_mm": 0.05}, "views": 120, "held_out_px": 0.3,
        "a": {"width": 1440, "height": 1080, "fx": 1094.0, "phone_number": 1}, "b": {"width": 1440, "height": 1080, "fx": 1101.0, "phone_number": 2}})
}

fn read(v: &serde_json::Value) -> Result<Rig, String> {
    let path = std::env::temp_dir().join(format!("easyscanner-rig-{}-{:?}.json", std::process::id(), std::thread::current().id()));
    std::fs::write(&path, v.to_string()).unwrap();
    let r = Rig::read(&path);
    std::fs::remove_file(&path).unwrap();
    r
}

#[test]
fn pair_json_says_where_b_is_in_as_frame() {
    let r = read(&file()).unwrap();
    // a point ahead of b, in a's frame: x_a = r x_b + t
    assert!(norm(sub(r.b_in_a().to_cam([0.0, 0.0, 100.0]), [0.0, -100.0, 80.0])) < 1e-9);
    // b's lens is at t, and what a sees there b has at its own middle
    let rig = Pose { r: rodrigues([2.6, 0.3, -0.1]), t: [-120.0, 90.0, 320.0] };
    let b = r.eye_of(B, &rig);
    assert!(norm(sub(rig.to_cam(b.camera_position()), [0.0, -160.0, 0.0])) < 1e-9);
    // a place on the board is one place, whoever is asked, and back it comes to the rig's pose
    let x = [40.0, 70.0, -12.0];
    assert!(norm(sub(r.b_in_a().to_cam(b.to_cam(x)), rig.to_cam(x))) < 1e-9);
    let back = r.rig_of(B, &b);
    assert!(norm(sub(back.t, rig.t)) < 1e-9 && rotation_distance(&back.r, &rig.r) < 1e-7);
    assert_eq!(r.rig_of(A, &rig).t, rig.t);
    // one plane of light: its normal is made one long, and what lies on it for a does so for b
    let ((na, da), (nb, db)) = (r.plane_of(A).unwrap(), r.plane_of(B).unwrap());
    assert_eq!((na, da), ([0.0, -1.0, 0.0], 80.0));
    let p = ray_plane([0.1, -0.3, 1.0], na, da).unwrap();
    assert!((dot(nb, r.b_in_a().to_board(p)) - db).abs() < 1e-9 && (norm(nb) - 1.0).abs() < 1e-12);
    // the mount's own error, by the distance
    assert!((r.off_mm(300.0) - 0.05f64.hypot(300.0 * 0.01f64.to_radians())).abs() < 1e-12);
}

#[test]
fn a_calibration_that_cannot_be_is_refused() {
    let bad = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut v = file();
        f(&mut v);
        read(&v).unwrap_err()
    };
    assert!(bad(&|v| v["schema"] = json!("easyscanner.pair.v2")).contains("schema"));
    assert!(bad(&|v| v["b_in_a"]["r"][0] = json!([1.1, 0, 0])).contains("no rotation"));
    assert!(bad(&|v| v["b_in_a"]["r"] = json!([[1, 0, 0], [0, 1, 0], [0, 0, -1]])).contains("no rotation"));
    assert!(bad(&|v| v["b_in_a"]["t_mm"] = json!([0, 0, 0])).contains("apart"));
    assert!(bad(&|v| v["laser"]["n"] = json!([0, 0, 0])).contains("direction"));
    assert!(bad(&|v| v["sure"]["turn_deg"] = json!(-1)).contains("sure"));
    assert!(Rig::read(Path::new("nowhere/pair.json")).is_err());
    // less than all of it will do
    let mut v = file();
    for k in ["laser", "sure", "a", "b", "views"] {
        v.as_object_mut().unwrap().remove(k);
    }
    let r = read(&v).unwrap();
    let k = Bench::new(Layout::Upright, Part::Plain).k[A];
    assert!(r.plane_of(A).is_none() && r.sure.turn_deg > 0.0 && r.fits(A, &k));
    // another focal length or another size is another calibration's
    let r = read(&file()).unwrap();
    assert!(r.fits(A, &k) && r.fits(B, &Intrinsics { fx: 1101.0, ..k }));
    assert!(!r.fits(A, &Intrinsics { fx: 1101.0, ..k }) && !r.fits(A, &k.for_frame(720, 540)));
}

/// Two phones' poses from what each saw of the board, noise and all: how far the object is off by each, and by both.
#[test]
fn the_pose_of_both_is_better_than_either() {
    for layout in LAYOUTS {
        let bench = Bench::new(layout, Part::Mixed);
        let rig = bench.rig();
        let mut r = Rand::new(3);
        // a and b alike; b seeing worse; and b's figure for itself wrong by three
        for (name, px, says) in [("alike", [0.4, 0.4], [1.0, 1.0]), ("b half as good", [0.4, 0.8], [1.0, 1.0]), ("b says a third", [0.4, 0.4], [1.0, 1.0 / 3.0])] {
            let (mut sum, mut by_parts, mut n) = ([0.0; 3], 0.0, 0.0);
            for i in 0..300 {
                let truth = bench.looking(TARGET, 1.2 * i as f64, r.within(45.0, 75.0), r.within(-20.0, 20.0));
                let told = [A, B].map(|eye| {
                    let cam = Camera::new(&bench.k[eye], 1440, 1080);
                    let pose = bench.eye_of(eye, &truth);
                    // the map: a hundred places about, their share of the error in the noise
                    let (mut x, mut at) = (Vec::new(), Vec::new());
                    for _ in 0..100 {
                        let p = [r.within(20.0, 270.0), r.within(20.0, 270.0), r.within(-40.0, 0.0)];
                        if let Some(q) = bench.pixel(eye, pose.to_cam(p)) {
                            x.push(p);
                            at.push([q[0] + 5.0 * px[eye] * r.gauss(), q[1] + 5.0 * px[eye] * r.gauss()]);
                        }
                    }
                    let s = solve_pose(&cam, &x, &at, &pose, &STILL, &vec![mat::eye(); x.len()], None, 1e3);
                    // about what such noise comes to: 0.9 mm for 2 px
                    let off = 0.45 * 5.0 * px[eye] * says[eye];
                    Some(Told { pose: s.pose, sigma_mm: off, how: How::Board })
                });
                let f = rig.fuse(told, TARGET, |_| panic!("apart"));
                let one = f.one.unwrap();
                assert_eq!(one.by, By::Both);
                let [a, b] = [A, B].map(|i| rig.rig_of(i, &told[i].unwrap().pose));
                // the object, 30 mm about its middle
                let off = |p: &Pose| {
                    let of = |d: V3| norm(sub(p.to_board(truth.to_cam(add(TARGET, d))), add(TARGET, d))).powi(2);
                    ([[30.0, 0.0, 0.0], [-30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, -30.0, 0.0], [0.0, 0.0, -30.0]].map(of).iter().sum::<f64>()) / 5.0
                };
                for (s, p) in sum.iter_mut().zip([&a, &b, &one.pose]) {
                    *s += off(p);
                }
                by_parts += off(&Pose::lerp(&a, &b, 0.5));
                n += 1.0;
            }
            let [a, b, both] = sum.map(|s| (s / n).sqrt());
            let mean = (by_parts / n).sqrt();
            eprintln!("{layout:?}, {name}: a {a:.3} mm, b {b:.3}, both {both:.3}; the plain mean {mean:.3}");
            assert!(both < 0.8 * a.min(b) || name != "alike", "{both:.3} of {a:.3} and {b:.3}");
            assert!(both < 1.02 * a.min(b), "{both:.3} of {a:.3} and {b:.3}");
        }
    }
}

#[test]
fn what_a_phone_says_of_itself_is_brought_to_one_measure() {
    let told = |sigma_mm: f64, how: How| Told { pose: Pose { r: rodrigues([3.0, 0.0, 0.0]), t: [0.0, 0.0, 300.0] }, sigma_mm, how }.off_mm();
    // the map's 0.1 is 0.4, and what its points share comes on top; the result holds it with 0.6 already
    assert!((told(0.6f64.hypot(0.1), How::Map) - 0.4f64.hypot(MAP_SHARED_MM)).abs() < 1e-9 && told(0.5, How::Map) == MAP_SHARED_MM);
    assert!((told(0.4, How::Board) - 0.447).abs() < 1e-3);
    assert_eq!(told(f64::NAN, How::Map), UNSAID_MM);
}

#[test]
fn poses_too_far_apart_are_never_averaged() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let rig = bench.rig();
    let truth = bench.looking(TARGET, 10.0, 60.0, 0.0);
    let told = |w: V3, v: V3| {
        let b = bench.eye_of(B, &off_by(&truth, w, v, TARGET));
        [Some(Told { pose: truth, sigma_mm: 0.3, how: How::Board }), Some(Told { pose: b, sigma_mm: 0.3, how: How::Board })]
    };
    // within what both may be off: how far is told
    let f = rig.fuse(told([0.0, 0.002, 0.0], [0.6, 0.0, 0.0]), TARGET, |_| panic!());
    let a = f.apart.unwrap();
    assert!((a.mm - 0.6).abs() < 1e-6 && (a.deg - 0.002f64.to_degrees()).abs() < 1e-6 && a.most < 1.0, "{a:?}");
    // a turn about the object moves the camera by the lever, and the object not at all: the mean keeps it where both have it
    let f = rig.fuse(told([0.004, 0.0, 0.0], [0.0; 3]), TARGET, |_| panic!()).one.unwrap();
    let (object, lens) = (norm(sub(f.pose.to_board(truth.to_cam(TARGET)), TARGET)), norm(sub(f.pose.camera_position(), truth.camera_position())));
    assert!(object < 0.15 && lens > 0.5, "{object} {lens}");
    // farther: whose it is, is asked, and nobody's when nothing tells
    for (w, v) in [([0.0; 3], [4.0, 0.0, 0.0]), ([0.03, 0.0, 0.0], [0.0; 3])] {
        for (which, by) in [(Some(A), Some(By::One(A))), (Some(B), Some(By::One(B))), (None, None)] {
            let f = rig.fuse(told(w, v), TARGET, |_| which);
            assert_eq!((f.one.map(|o| o.by), f.apart.unwrap().most > 1.0), (by, true));
        }
    }
    // by b's pose what a scans is behind b: they contradict each other like any two, and who is right is asked
    for (which, by) in [(Some(A), Some(By::One(A))), (Some(B), Some(By::One(B))), (None, None)] {
        let f = rig.fuse(told([std::f64::consts::PI, 0.0, 0.0], [0.0, 0.0, -900.0]), TARGET, |_| which);
        assert_eq!((f.one.map(|o| o.by), f.apart.map(|a| a.most)), (by, Some(f64::INFINITY)));
    }
    // one alone
    let [a, b] = told([0.0; 3], [0.0; 3]);
    assert_eq!(rig.fuse([a, None], TARGET, |_| panic!()).one.unwrap().by, By::One(A));
    let f = rig.fuse([None, b], TARGET, |_| panic!());
    assert!(f.one.unwrap().by.name() == "b" && norm(sub(f.one.unwrap().pose.t, truth.t)) < 1e-9 && f.apart.is_none());
    assert!(rig.fuse([None, None], TARGET, |_| panic!()).one.is_none());
}

/// Each phone by itself, b a few milliseconds after a and a millimetre and a half beside it: that is no speed of the rig, and the next
/// pose, where the rig stands still, is no leap.
#[test]
fn two_poses_close_in_time_tell_no_speed() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let a = bench.looking(TARGET, 40.0, 60.0, 0.0);
    let b = off_by(&a, [0.0; 3], [1.5, 0.0, 0.0], TARGET);
    let mut way = Way::default();
    way.push(0, a);
    way.push(5_000_000, b);
    let off = way.off(66_000_000, Some(&scan_algo::geom::IDENTITY), TARGET, [&a, &off_by(&a, [0.0175, 0.0, 0.0], [0.0; 3], TARGET)]).unwrap();
    assert!(off[A] < LEAPS / 2.0 && off[B] > LEAPS, "{off:?}");
}

#[test]
fn the_way_so_far_tells_who_jumped() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let mut r = Rand::new(5);
    let sweep = super::scene::Sweep::new(&bench, &mut r, 40.0, 60.0);
    let (mut right, mut wrong, mut mute) = (0, 0, 0);
    for i in 0..400 {
        let mut way = Way::default();
        let t = |k: i64| (i as i64 + k) * 66_000_000;
        let at = |k: i64| sweep.pose((t(k) - 13_000_000_000) as f64 * 1e-9);
        let noisy = |p: &Pose, r: &mut Rand| off_by(p, r.vec(0.0006), r.vec(0.25), TARGET);
        for k in 0..3 {
            way.push(t(k), noisy(&at(k), &mut r));
        }
        let turn = mat_mul(&at(2).r, &transpose(&at(3).r));
        let good = noisy(&at(3), &mut r);
        // one of them jumped by a turn of 1 deg and 6 mm, some way
        let (w, v) = (normalize(r.vec(1.0)).unwrap(), normalize(r.vec(1.0)).unwrap());
        let bad = off_by(&good, scale(w, 0.0175), scale(v, 6.0), TARGET);
        let truth = i % 2;
        let p = if truth == A { [&good, &bad] } else { [&bad, &good] };
        match nearer(way.off(t(3), Some(&turn), TARGET, p).unwrap()) {
            Some(i) if i == truth => right += 1,
            Some(_) => wrong += 1,
            None => mute += 1,
        }
        // no gyroscope, too long ago, the same moment again: it says nothing
        assert!(way.off(t(3), None, TARGET, p).is_none() && way.off(t(9), Some(&turn), TARGET, p).is_none() && way.off(t(2), Some(&turn), TARGET, p).is_none());
    }
    eprintln!("a jump of 1 deg and 6 mm: the right one {right}, the wrong one {wrong}, not told {mute} of 400");
    assert!(right > 380 && wrong == 0);
    assert_eq!([nearer([0.5, 6.0]), nearer([3.0, 1.0]), nearer([1.6, 2.6]), nearer([4.0, 9.0])], [Some(A), Some(B), None, None]);
}
