//! The line and the texture of rendered pairs whose depth is known.

use super::*;
use crate::rig::scene::{Bench, LAYOUTS, Layout, Part, Rand, TARGET};

/// A solid full of grain: how bright the place `x` (mm) is, whatever surface goes through it.
fn grain(x: V3) -> f64 {
    let hash = |i: [i64; 3], k: i64| {
        let h = (i[0].wrapping_mul(0x2545_f491_4f6c_dd1d) ^ i[1].wrapping_mul(0x9e37_79b9_7f4a_7c15u64 as i64) ^ i[2].wrapping_mul(0x5851_f42d_4c95_7f2d) ^ k.wrapping_mul(0x1405_7b7e_f767_814f)) as u64;
        let h = (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((h ^ (h >> 32)) & 0xffff) as f64 / 65535.0
    };
    let mut v = 0.0;
    for (k, (size, high)) in [(1.6, 60.0), (3.7, 70.0), (11.0, 50.0)].into_iter().enumerate() {
        let p = x.map(|c| c / size + 100.0);
        let (i, f) = (p.map(|c| c.floor() as i64), p.map(|c| c - c.floor()));
        let f = f.map(|c| c * c * (3.0 - 2.0 * c));
        let mut s = 0.0;
        for c in 0..8 {
            let d = [c & 1, c >> 1 & 1, c >> 2 & 1];
            let w: f64 = (0..3).map(|a| if d[a] == 1 { f[a] } else { 1.0 - f[a] }).product();
            s += w * hash([i[0] + d[0], i[1] + d[1], i[2] + d[2]], k as i64);
        }
        v += high * s;
    }
    30.0 + v
}

/// What an eye sees by the LEDs of the flash, the laser's line in it, the other phone's exposure being another.
fn render(bench: &Bench, eye: usize, rig: &Pose, line: &[([f64; 2], bool)], seed: u64) -> Grey {
    let (pose, k) = (bench.eye_of(eye, rig), &bench.k[eye]);
    let (w, h, c) = (k.width as usize, k.height as usize, pose.camera_position());
    let (dim, dark) = [(1.0, 0.0), (0.72, 14.0)][eye];
    let mut px = vec![0u8; w * h];
    px.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let mut r = Rand::new(seed * 10_000 + 5000 * eye as u64 + y as u64);
        for (x, o) in row.iter_mut().enumerate() {
            let d = mat_t_vec(&pose.r, k.ray(x as f64, y as f64));
            let v = bench.part.cast(c, d).map_or(20.0, |(s, _)| grain(add(c, scale(d, s))));
            *o = (dim * v + dark + 1.5 * r.gauss()).clamp(0.0, 255.0) as u8;
        }
    });
    for (p, _) in line {
        for (dx, dy) in (-3..=3).flat_map(|i| (-3..=3).map(move |j| (i, j))) {
            let (x, y) = ((p[0].round() as i64 + dx).clamp(0, w as i64 - 1) as usize, (p[1].round() as i64 + dy).clamp(0, h as i64 - 1) as usize);
            let far = (x as f64 - p[0]).hypot(y as f64 - p[1]);
            px[y * w + x] = (px[y * w + x] as f64).max(250.0 * (-0.5 * (far / 1.6).powi(2)).exp()) as u8;
        }
    }
    Grey { w, h, px }
}

fn pixels(l: &crate::rig::scene::Look) -> Vec<[f32; 2]> {
    l.line.iter().map(|p| p.0.map(|v| v as f32)).collect()
}

fn ready(s: &Stereo, [a, b]: &[Grey; 2], lines: &[crate::rig::scene::Look; 2]) -> [Picture; 2] {
    s.ready((a.clone(), &pixels(&lines[A])), (b.clone(), &pixels(&lines[B])))
}

fn stereo(b: &Bench) -> Stereo {
    Stereo::new(&b.rig(), [&b.k[A], &b.k[B]]).unwrap()
}

#[test]
fn the_line_seen_by_both_lies_on_the_plane_and_shows_when_it_does_not() {
    for layout in LAYOUTS {
        let bench = Bench::new(layout, Part::Mixed);
        let (s, plane) = (stereo(&bench), bench.plane);
        let mut r = Rand::new(8);
        let (mut offs, mut gains, mut spread) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..60 {
            let rig = bench.looking(add(TARGET, r.vec(25.0)), 6.0 * i as f64, r.within(45.0, 75.0), r.within(-15.0, 15.0));
            let [a, b] = bench.flash(&rig, &mut r);
            let l = s.line(&pixels(&a), &pixels(&b), plane);
            assert!(l.points > 200 && l.pieces.len() == 3, "{layout:?} {i}: {} of {} and {}", l.points, a.line.len(), b.line.len());
            offs.push(l.off_mm);
            gains.extend(l.pieces.iter().map(|p| p.gain));
            spread.extend(l.pieces.iter().map(|p| p.spread_mm));
        }
        let rms = (offs.iter().map(|v| v * v).sum::<f64>() / 60.0).sqrt();
        eprintln!("{layout:?}: the line is {rms:.4} mm off its plane a flash, its points {:.3}; the scan {:.1} times that", median(&mut spread), median(&mut gains));
        assert!(rms < 0.02);
        // what moved is told by what each piece says such a move does
        for (name, moved, turn, by, laser) in [
            ("b turned", bench.clone().b_moved([0.002, -0.0015, 0.001], [0.0; 3]), [0.002, -0.0015, 0.001], [0.0; 3], false),
            ("b moved", bench.clone().b_moved([0.0; 3], [0.4, -0.3, 0.5]), [0.0; 3], [0.4, -0.3, 0.5], false),
            ("the laser turned", bench.clone().laser_moved([0.002, 0.0015, -0.001], [0.2, 0.3, 0.1]), [0.0; 3], [0.0; 3], true),
        ] {
            let (mut most, mut left) = (0.0f64, 0.0f64);
            for i in 0..12 {
                let rig = bench.looking(TARGET, 30.0 * i as f64, 60.0, 0.0);
                let [a, b] = moved.flash(&rig, &mut r);
                let l = s.line(&pixels(&a), &pixels(&b), plane);
                assert!(!l.pieces.is_empty(), "{layout:?} {name} {i}");
                for p in &l.pieces {
                    let told = if laser {
                        // the plane's shift and tilts, in its own directions
                        let ahead = normalize(sub(add([0.0, 0.0, 1.0], s.b_in_a.r.map(|r| r[2])), scale(plane.0, dot(plane.0, add([0.0, 0.0, 1.0], s.b_in_a.r.map(|r| r[2])))))).unwrap();
                        let along = cross(plane.0, ahead);
                        let at = |u: f64, v: f64| {
                            // where the true plane is off the calibrated one
                            let x = add(scale(ahead, v), scale(along, u));
                            let x = add(x, scale(plane.0, plane.1 - dot(plane.0, x)));
                            (moved.plane.1 - dot(moved.plane.0, x)) / dot(moved.plane.0, plane.0)
                        };
                        let mid = at(0.0, AHEAD_MM);
                        p.plane[0] * mid + p.plane[1] * (at(TILT_MM, AHEAD_MM) - mid) + p.plane[2] * (at(0.0, AHEAD_MM + TILT_MM) - mid)
                    } else {
                        p.mount.iter().zip(turn.iter().chain(&by)).map(|(m, v)| m * v).sum()
                    };
                    most = most.max(p.off_mm.abs());
                    left = left.max((p.off_mm - told).abs());
                }
            }
            eprintln!("{layout:?}, {name}: up to {most:.2} mm off the plane, told to {left:.3}");
            assert!(most > 0.2 && left < 0.12 * most + 0.03, "{layout:?} {name}: {most:.3} {left:.3}");
        }
    }
}

#[test]
fn what_only_one_of_them_sees_is_no_fault_of_the_mount() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let s = stereo(&bench);
    let mut r = Rand::new(2);
    let rig = bench.looking(TARGET, 90.0, 60.0, 0.0);
    let [a, b] = bench.flash(&rig, &mut r).map(|l| pixels(&l));
    // most of the line is not there in b, or at some other place
    let cut: Vec<[f32; 2]> = b.iter().copied().filter(|p| p[0] < 500.0).collect();
    let l = s.line(&a, &cut, bench.plane);
    assert!(l.points == 0 || l.off_mm.abs() < 0.05, "{l:?}");
    let aside: Vec<[f32; 2]> = b.iter().map(|p| if (p[0] as i32 / 90) % 3 == 0 { [p[0], p[1] + 9.0] } else { *p }).collect();
    let l = s.line(&a, &aside, bench.plane);
    assert!(l.points > 100 && l.off_mm.abs() < 0.05, "{} {}", l.points, l.off_mm);
    // nothing to go by
    for (a, b) in [(&a[..0], &b[..]), (&a[..], &b[..0]), (&a[..10], &b[..]), (&a[..], &b[..1])] {
        assert_eq!(s.line(a, b, bench.plane).points, 0);
    }
}

/// Depth by texture at two distances, with the lens's bend, noise and another brightness: against the rendered truth.
#[test]
fn texture_gives_its_depth() {
    let mut table = String::new();
    for (layout, base, turned, far) in [(Layout::Upright, 150.0, 8.0, 300.0), (Layout::Upright, 150.0, 8.0, 600.0), (Layout::Upright, 180.0, 12.0, 420.0), (Layout::Across, 180.0, 12.0, 420.0)] {
        let bench = Bench::with(layout, Part::Mixed, base, turned);
        let s = stereo(&bench);
        let mut r = Rand::new(6);
        // so far from the lenses, whatever the axes cross at
        let near = bench.looking(TARGET, 70.0, 62.0, 4.0);
        let c = near.camera_position();
        let k = far / norm(sub(c, TARGET));
        let c = add(TARGET, scale(sub(c, TARGET), k));
        let rig = Pose { r: near.r, t: scale(mat_vec(&near.r, c), -1.0) };
        let lines = bench.flash(&rig, &mut r);
        let greys = [A, B].map(|e| render(&bench, e, &rig, &lines[e].line, 1));
        let o = Search { near: 0.5 * far, far: 1.8 * far, across_px: 1.0, most: 300 };
        // the quickest of a few, to be read and not asserted: the machine has other work
        let (mut d, mut ms) = (Vec::new(), [f64::INFINITY; 2]);
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            let pics = ready(&s, &greys, &lines);
            let t1 = std::time::Instant::now();
            d = s.depths(&pics[A], &pics[B], &o);
            ms = [ms[0].min((t1 - t0).as_secs_f64() * 1e3), ms[1].min(t1.elapsed().as_secs_f64() * 1e3)];
        }
        let cam = rig.camera_position();
        // the truth along each corner's own ray
        let mut e: Vec<(f64, f64, f64)> = d
            .iter()
            .map(|d| {
                let way = mat_t_vec(&rig.r, d.x);
                let (t, _) = bench.part.cast(cam, way).unwrap();
                ((1.0 - t) * norm(way), d.off_mm, d.across_px)
            })
            .collect();
        let wild = e.iter().filter(|e| e.0.abs() > 0.02 * far).count();
        e.retain(|e| e.0.abs() <= 0.02 * far);
        let n = e.len() as f64;
        let rms = (e.iter().map(|e| e.0 * e.0).sum::<f64>() / n).sqrt();
        let mid = median(&mut e.iter().map(|e| e.0.abs()).collect::<Vec<_>>());
        let bias = e.iter().map(|e| e.0).sum::<f64>() / n;
        let told = (e.iter().map(|e| (e.0 / e.1).powi(2)).sum::<f64>() / n).sqrt();
        let across = (e.iter().map(|e| e.2 * e.2).sum::<f64>() / n).sqrt();
        table += &format!("{layout:?}, {base} mm, {far} mm away: {} depths, {wild} wild; {mid:.3} mm off at the median, {rms:.3} rms, {bias:+.3} mean, {told:.1} of what it says; {across:.2} px beside the line; {:.1} ms to make the pictures ready, {:.1} to search them\n", d.len(), ms[0], ms[1]);
        assert!(d.len() > 120 && wild * 50 <= d.len(), "{table}");
        assert!(mid < 0.12 * (far / 300.0).powi(2) && told < 2.5 && across < 0.2, "{table}");
        // none on the laser's line
        assert!(d.iter().all(|d| lines[A].line.iter().all(|p| (p.0[0] - d.px[0]).hypot(p.0[1] - d.px[1]) > 15.0)), "{table}");
        assert!(d.iter().all(|d| norm(sub(d.lit().x, d.x)) == 0.0));
    }
    eprint!("{table}");
}

/// A mount that turned shows beside the lines, as each corner says it would; pictures that have nothing in common give nothing.
#[test]
fn a_turned_mount_shows_across_the_lines() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let (turn, by) = ([0.0022, -0.0012, 0.0016], [0.2, 0.0, -0.2]);
    let moved = bench.clone().b_moved(turn, by);
    let s = stereo(&bench);
    let mut r = Rand::new(6);
    let rig = bench.looking(TARGET, 20.0, 60.0, 0.0);
    let lines = moved.flash(&rig, &mut r);
    let pics = ready(&s, &[A, B].map(|e| render(&moved, e, &rig, &lines[e].line, 2)), &lines);
    let o = Search { near: 250.0, far: 700.0, across_px: 8.0, most: 240 };
    let d = s.depths(&pics[A], &pics[B], &o);
    let mut left: Vec<f64> = d.iter().map(|d| (d.across_px - d.mount.iter().zip(turn.iter().chain(&by)).map(|(m, v)| m * v).sum::<f64>()).abs()).collect();
    let mut px: Vec<f64> = d.iter().map(|d| d.across_px.abs()).collect();
    let (left, px) = (median(&mut left), median(&mut px));
    eprintln!("b turned by 0.16 deg: {} corners {px:.2} px beside their lines, told to {left:.2}", d.len());
    assert!(d.len() > 80 && px > 1.0 && left < 0.15);
    // noise
    let noise = |seed: u64| {
        let mut r = Rand::new(seed);
        Picture::of(Grey { w: 1440, h: 1080, px: (0..1440 * 1080).map(|_| (120.0 + 25.0 * r.gauss()).clamp(0.0, 255.0) as u8).collect() }, &[])
    };
    // nor is there room for a piece in the smallest pictures that are taken
    for (w, h) in [(16, 16), (40, 40), (58, 1080), (1440, 30)] {
        let small = || Picture::of(Grey { w, h, px: vec![100; w * h] }, &[]);
        assert!(s.depths(&small(), &small(), &o).is_empty() && s.depths(&pics[A], &small(), &o).is_empty() && s.depths(&small(), &pics[B], &o).is_empty());
    }
    let none = s.depths(&noise(1), &noise(2), &o);
    assert!(none.len() < 4, "{}", none.len());
    assert!(s.depths(&pics[A], &noise(3), &o).len() < 4);
}
