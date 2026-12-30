//! Two made-up phones on a mount ([`crate::rig::scene`]) scan a part: what their engines and trackers would say of each flash is
//! given to [`Joint`], in every order and with everything that can be missing.

use super::*;
use crate::boardless::Held;
use crate::refine::{ADJUST_JSON, ADJUSTED_PLY};
use crate::rig::scene::{Bench, Layout, Look as Sees, Part, Rand, Sweep, TARGET, off_by};
use easyscanner_engine::KIND_GYRO;
use easyscanner_track::tracker::Joined;
use scan_algo::config::{self, IntrinsicsFile, SavedPlane};
use scan_algo::geom::{euler_xyz_deg, ray_plane};
use scan_algo::imu::{ImuCalib, save_imu_calib};

const FLASH_NS: i64 = 66_666_667;
/// The flash's middle after the frame's own time.
const AT_NS: i64 = 40_000_000;
/// b's clock is so far ahead of a's.
const AHEAD_NS: [i64; 2] = [0, 7_000_000_123];

/// What a phone has to say of a flash.
#[derive(Clone, Copy)]
enum Says {
    /// Where it is, so far off (turn, shift), by the board or by its map.
    Pose(How, V3, V3),
    /// It is lost.
    Lost,
    /// It is in a part of the way with a frame of its own.
    Part(usize),
    /// It has no frame of it.
    Nothing,
}

const GOOD: Says = Says::Pose(How::Map, [0.0; 3], [0.0; 3]);

struct Run {
    joint: Joint,
    dir: PathBuf,
    /// As the mount is, which may be another than its calibration says.
    bench: Bench,
    r: Rand,
    gyro: [i64; 2],
    y: Vec<u8>,
    c: Vec<u8>,
    /// Where each part's own frame is on the board.
    parts: Pose,
    /// How large the pictures come, of those the lenses were calibrated on.
    size: f64,
    /// The frames given have no number and no moment on a's clock.
    unknown: bool,
}

/// The two engines' folders of a pair with their calibrations, and what they were configured with.
fn folders(name: &str, bench: &Bench) -> (PathBuf, [PathBuf; 2], Value) {
    let dir = std::env::temp_dir().join(format!("easyscanner-joint-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let rig = bench.rig();
    let engines = [A, B].map(|i| {
        let e = dir.join(format!("{}.engine", EYES[i]));
        fs::create_dir_all(&e).unwrap();
        let k = bench.k[i];
        let f = IntrinsicsFile { fx: k.fx, fy: k.fy, cx: k.cx, cy: k.cy, dist: k.dist.to_vec(), calibrated: true, width: 1440, height: 1080, camera_id: Some("0".into()), focus_diopters: None, rms_px: None };
        config::save_intrinsics(&e, &f).unwrap();
        let (n, d) = rig.plane_of(i).unwrap();
        config::save_plane(&e, "0", &SavedPlane { n, d, k: Some(k) }, 0.1, 1000).unwrap();
        let c = ImuCalib { q_ci_wxyz: [1.0, 0.0, 0.0, 0.0], offset_ms: 0.0, gyro_bias_rad_s: [0.0; 3], rms_deg: 0.1, pairs: 100, spread_deg: [10.0; 3], timestamp_source: "realtime".into(), saved_unix_s: None, mid_exposure_offset_ms: Some(0.0) };
        save_imu_calib(&e, "0", &c).unwrap();
        e
    });
    (dir, engines, json!({"camera": {"id": "0", "timestamp_source": "realtime"}, "draw": {"corners": true}}))
}

fn start(name: &str, bench: Bench, there: Option<Bench>, adjust: When) -> Run {
    let (dir, engines, config) = folders(name, &bench);
    let joint = Joint::new(Options { rig: bench.rig(), adjust, wait: true }, &dir.join("joint"), engines, [&config, &config]).unwrap();
    let parts = Pose { r: rodrigues([0.02, -0.01, 0.4]), t: [40.0, -25.0, 12.0] };
    // both are there from the start
    joint.back(A);
    joint.back(B);
    Run { joint, dir, bench: there.unwrap_or(bench), r: Rand::new(11), gyro: [0; 2], y: vec![90; 1440 * 1080], c: vec![128; 720 * 540], parts, size: 1.0, unknown: false }
}

/// The time of a phone's frame of flash `n` on its own clock.
fn ts(eye: usize, n: i64) -> i64 {
    n * FLASH_NS + AHEAD_NS[eye] - AT_NS
}

/// What the camera says of a frame, and whether the strobe knows the flash that lit it.
fn meta(known: bool) -> FrameMeta {
    let of = |v: i64| known.then_some(v);
    FrameMeta { exposure_ns: Some(66_000_000), skew_ns: Some(29_650_000), duration_ns: Some(FLASH_NS), flash_at_ns: of(AT_NS), flash_ns: of(300_000), laser: known.then_some(true) }
}

/// The lines of the log of a pair that is closed.
fn log_of(dir: &Path) -> Vec<Value> {
    fs::read_to_string(dir.join("joint").join(JOINT_JSONL)).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

impl Run {
    fn command(&self, code: i32, arg: &str, answer: &str) -> Option<String> {
        self.joint.after(code, arg, [answer, answer])
    }

    fn open(&self, id: &str) -> Option<String> {
        let arg = json!({"dir": self.dir.join("a.engine/sessions").join(id), "session_id": id, "started_utc": "", "photos": false, "fresh": true});
        self.command(cmd::PHOTOS_START, &arg.to_string(), "photos on -> s")
    }

    /// What waits for the other phone is worked off.
    fn flush(&self) {
        assert_eq!(self.command(cmd::LOG_OPEN, "", ""), None);
    }

    /// What the gyroscopes felt until a while after `t_ns`, the rig's way being `way`, by a's clock.
    fn feel(&mut self, t_ns: i64, way: &dyn Fn(i64) -> Pose) {
        for eye in [A, B] {
            let (mut ts, mut v) = (Vec::new(), Vec::new());
            self.gyro[eye] = self.gyro[eye].max(t_ns - 300_000_000);
            while self.gyro[eye] < t_ns + 20_000_000 {
                let t = self.gyro[eye];
                let [p, q] = [t - 1_000_000, t + 1_000_000].map(|t| self.bench.eye_of(eye, &way(t)));
                ts.push(t + AHEAD_NS[eye]);
                v.extend(scale(log(&mat_mul(&p.r, &transpose(&q.r))), 500.0).map(|v| v as f32));
                self.gyro[eye] += 5_000_000;
            }
            self.joint.imu(eye, KIND_GYRO, &ts, &v);
        }
    }

    /// Flash `n` with the rig at `rig`: what each phone says of it, `first` before the other.
    fn flash(&mut self, n: i64, rig: &Pose, says: [Says; 2], first: usize) {
        let sees = self.bench.flash(rig, &mut self.r);
        for eye in [first, 1 - first] {
            self.give(eye, n, rig, &sees[eye], says[eye], Parts::default(), None);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn give(&mut self, eye: usize, n: i64, rig: &Pose, sees: &Sees, says: Says, parts: Parts, doubt: Option<i64>) {
        self.give_as((!self.unknown).then_some(n), eye, n, rig, sees, says, parts, doubt);
    }

    /// `n`: when it was. `known`: the flash's number, as far as that is known.
    #[allow(clippy::too_many_arguments)]
    fn give_as(&mut self, known: Option<i64>, eye: usize, n: i64, rig: &Pose, sees: &Sees, says: Says, mut parts: Parts, doubt: Option<i64>) {
        let Some(out) = self.result(eye, rig, sees, says, &mut parts) else { return };
        let (w, hgt) = ((1440.0 * self.size) as usize, (1080.0 * self.size) as usize);
        let frame = YuvFrame { width: w, height: hgt, y: &self.y, y_stride: 1440, u: &self.c, v: &self.c, uv_stride: 720, uv_pixel_stride: 1 };
        let meta = meta(known.is_some());
        self.joint.frame(Seen { eye, n: known, t_ns: known.map(|n| n * FLASH_NS), ts_ns: ts(eye, n), meta, out: &out, frame: &frame, parts, doubt, shape: None });
    }

    /// The result of a phone's frame; `None` where it has none.
    fn result(&mut self, eye: usize, rig: &Pose, sees: &Sees, says: Says, parts: &mut Parts) -> Option<Vec<f32>> {
        let k = self.bench.k[eye].for_frame((1440.0 * self.size) as u32, (1080.0 * self.size) as u32);
        let size = self.size;
        let mut out = vec![0f32; h::LEN];
        for (i, v) in [(h::SCAN_ON, 1.0), (h::PHOTO_STATE, 8.0), (h::FX, k.fx), (h::FY, k.fy), (h::CX, k.cx), (h::CY, k.cy), (h::REPROJ_RMS, 0.3), (h::POSE_MARGIN, 10.0), (h::GATE_REASON, 1.0)] {
            out[i] = v as f32;
        }
        let layer = |out: &mut Vec<f32>, kind: f32, px: Vec<[f64; 2]>| {
            out.extend([kind, 2.0, px.len() as f32]);
            out.extend(px.iter().flatten().map(|v| ((v + 0.5) * size - 0.5) as f32));
        };
        let on = |part: bool| sees.line.iter().filter(|p| p.1 == part).map(|p| p.0).collect::<Vec<_>>();
        match says {
            Says::Nothing => return None,
            Says::Lost => layer(&mut out, layer::LASER_RAW, sees.line.iter().map(|p| p.0).collect()),
            Says::Part(part) => {
                layer(&mut out, layer::LASER_RAW, sees.line.iter().map(|p| p.0).collect());
                // x_board = parts.to_cam(x_part)
                let p = self.bench.eye_of(eye, rig);
                let pose = Pose { r: mat_mul(&p.r, &self.parts.r), t: p.to_cam(self.parts.t) };
                let (n, d) = self.joint.rig.plane_of(eye).unwrap();
                let points = sees.line.iter().map(|p| (p.0.map(|v| v as f32), ray_plane(k.ray(p.0[0], p.0[1]), n, d).unwrap())).collect();
                parts.held = Some(Held { part, pose, sigma_mm: 0.7, points });
            }
            Says::Pose(how, w, v) => {
                // off where the part is, by its own noise and by what is asked for
                let rig = off_by(rig, add(w, self.r.vec(0.0005)), add(v, self.r.vec(0.1)), TARGET);
                let p = self.bench.eye_of(eye, &rig);
                let (c, e) = (p.camera_position(), euler_xyz_deg(&transpose(&p.r)));
                for a in 0..3 {
                    (out[h::CAM_X + a], out[h::ROLL + a]) = (c[a] as f32, e[a] as f32);
                }
                (out[h::DETECTED], out[h::GATE_REASON]) = (1.0, 0.0);
                (out[h::POSE_FROM_MARKERS], out[h::POSE_SIGMA_MM]) = if how == How::Map { (1.0, 0.61) } else { (0.0, 0.3) };
                if how == How::Board {
                    let noisy = sees.corners.iter().map(|c| c.1.map(|v| v + 0.3 * self.r.gauss())).collect();
                    layer(&mut out, layer::CORNERS, noisy);
                }
                layer(&mut out, layer::LASER_IN, on(true));
                layer(&mut out, layer::LASER_OUT, on(false));
            }
        }
        Some(out)
    }

    /// Moments of the scan, and those kept aside.
    fn frames(&self) -> (u64, u64) {
        let s = &self.joint.status()["adjust"];
        (s["frames"].as_u64().unwrap(), s["held"].as_u64().unwrap())
    }

    fn by(&self, whose: &str) -> u64 {
        self.joint.status()["by"][whose].as_u64().unwrap()
    }

    fn end(self) -> (Vec<String>, PathBuf) {
        (self.joint.close(), self.dir)
    }
}

/// The points of a written cloud: how far off the part, rms, mm, and how many.
fn off(ply: &Path, part: Part) -> (f64, usize) {
    let b = fs::read(ply).unwrap();
    let at = b.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
    let v: Vec<f64> = b[at..]
        .as_chunks::<15>()
        .0
        .iter()
        .map(|p| {
            let c = |i: usize| f32::from_le_bytes(p[4 * i..4 * i + 4].try_into().unwrap()) as f64;
            // z up over the board's lower left corner there
            part.off([c(0), 288.0 - c(1), -c(2)]).clamp(-3.0, 3.0)
        })
        .collect();
    ((v.iter().map(|v| v * v).sum::<f64>() / v.len() as f64).sqrt(), v.len())
}

#[test]
fn both_phones_make_one_scan() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let mut r = start("scan", bench.clone(), None, When::Live);
    assert_eq!((r.joint.cloud(0), r.open("20261230-120000")), (None, None));
    let mut hand = Rand::new(4);
    let mut n = 100;
    for (pass, az) in [0.0, 70.0, 200.0].into_iter().enumerate() {
        let sweep = Sweep::new(&bench, &mut hand, az, 45.0);
        n += 30;
        let t0 = n * FLASH_NS;
        for i in 0..60 {
            n += 1;
            let way = |t: i64| sweep.pose((t - t0) as f64 * 1e-9 - 2.0);
            r.feel(n * FLASH_NS, &way);
            let how = if i % 2 == 0 { How::Board } else { How::Map };
            r.flash(n, &way(n * FLASH_NS), [Says::Pose(How::Board, [0.0; 3], [0.0; 3]), Says::Pose(how, [0.0; 3], [0.0; 3])], i % 2);
        }
        // its picture is there from the first seconds; who has the last one is given none
        if pass == 0 {
            let (now, dots) = r.joint.cloud(0).expect("a picture");
            assert!(now > 0 && !dots.is_empty() && dots.iter().all(|d| (0.0..4.0).contains(&d[3])) && r.joint.cloud(now).is_none());
        }
    }
    let s = r.joint.status();
    assert_eq!((s["flashes"].as_u64(), r.by("ab"), s["last"]["ab"].as_f64()), (Some(180), 180, Some(1.0)), "{s}");
    assert!(s["apart_mm"].as_f64().unwrap() < 0.6 && s["apart_deg"].as_f64().unwrap() < 0.2 && s["watch"].is_null() && s["mount"]["state"] == "unknown", "{s}");
    // at the ends of a sweep the line may be beside the part
    let (frames, held) = r.frames();
    assert!((170..=180).contains(&frames) && held == 0, "{frames} {held}");
    let said = r.command(cmd::PHOTOS_STOP, "", "photos stopped").unwrap();
    assert!(said.contains(&format!("adjusted {frames} frames")), "{said}");
    // an export of both, and nothing left to say
    let said = r.command(cmd::EXPORT_PLY, "x/scan.ply", "exported 1 pts").unwrap();
    assert!(said.contains(&format!("adjusted {frames} frames")) && r.dir.join("joint/exports/scan_adjusted.ply").is_file(), "{said}");
    assert_eq!(r.joint.said(), Vec::<String>::new());
    let (last, dir) = r.end();
    assert!(last.iter().any(|l| l.starts_with("joint: 180 flashes: 180 by both phones")), "{last:?}");
    // a line a flash
    let lines = log_of(&dir);
    assert_eq!((lines.len(), lines[0]["n"].as_i64(), lines[0]["t_ns"].as_i64()), (180, Some(131), Some(131 * FLASH_NS)));
    assert!(lines.iter().all(|l| l["by"] == "ab" && l["how"][0] == "board" && l["r"][2][2].is_f64() && l["line"]["off_mm"].as_f64().unwrap().abs() < 0.05));
    assert!(lines[1]["how"][1] == "map" && lines.iter().filter(|l| l["depths"].is_u64()).count() == 36);
    let session = dir.join("joint/sessions/20261230-120000");
    let said: Value = serde_json::from_slice(&fs::read(session.join(ADJUST_JSON)).unwrap()).unwrap();
    let (rms, points) = off(&session.join(ADJUSTED_PLY), Part::Mixed);
    let told: u64 = lines.iter().map(|l| l["points"][0].as_u64().unwrap() + l["points"][1].as_u64().unwrap()).sum();
    eprintln!("a scan by both: {points} of {told} points confirmed, {rms:.3} mm off the part; {}", said["adjusted"]["fit"]);
    // three short sweeps: not every place was seen often enough
    assert!(rms < 0.33 && points as u64 > told * 2 / 5 && said["adjusted"]["fit"]["points"].as_u64() == Some(told));
    let _ = fs::remove_dir_all(&dir);
}

/// The first of two frames waits for the other, and not for one that will not come.
#[test]
fn a_flash_waits_for_the_other_phone_only_as_long_as_it_may_come() {
    let bench = Bench::new(Layout::Across, Part::Mixed);
    let mut r = start("late", bench.clone(), None, When::Off);
    let rig = bench.looking(TARGET, 40.0, 60.0, 0.0);
    let sees = r.bench.flash(&rig, &mut Rand::new(1));
    let give = |r: &mut Run, eye: usize, n: i64| r.give(eye, n, &rig, &sees[eye], GOOD, Parts::default(), None);
    let by = |r: &Run| [r.by("ab"), r.by("a"), r.by("b"), r.joint.status()["late"].as_u64().unwrap()];
    // b is not there yet: a goes on alone at once
    r.joint.gone(B);
    give(&mut r, A, 10);
    assert_eq!(by(&r), [0, 1, 0, 0]);
    // it comes: from now on it is waited for, whoever is first
    give(&mut r, B, 11);
    assert_eq!(by(&r), [0, 1, 0, 0]);
    give(&mut r, A, 11);
    assert_eq!(by(&r), [1, 1, 0, 0]);
    // b shows a later flash: 12 it never saw
    give(&mut r, A, 12);
    give(&mut r, B, 13);
    assert_eq!(by(&r), [1, 2, 0, 0]);
    give(&mut r, A, 13);
    assert_eq!(by(&r), [2, 2, 0, 0]);
    // b is late: two flashes more and it is not waited for; when it comes after all its points are taken too
    give(&mut r, A, 14);
    give(&mut r, A, 15);
    assert_eq!(by(&r), [2, 2, 0, 0]);
    give(&mut r, A, 16);
    assert_eq!(by(&r), [2, 3, 0, 0]);
    let before = r.frames().0;
    give(&mut r, B, 14);
    assert_eq!((by(&r), r.frames().0), ([2, 3, 0, 1], before + 1));
    give(&mut r, B, 15);
    give(&mut r, B, 16);
    assert_eq!(by(&r), [4, 3, 0, 1]);
    // it is gone: what waited goes, and nothing waits; until it is back
    give(&mut r, A, 17);
    r.joint.gone(B);
    assert_eq!(by(&r), [4, 4, 0, 1]);
    give(&mut r, A, 18);
    assert_eq!(by(&r), [4, 5, 0, 1]);
    r.joint.back(B);
    give(&mut r, A, 19);
    assert_eq!(by(&r), [4, 5, 0, 1]);
    give(&mut r, B, 19);
    // frames without a flash, or without a result, are no flashes
    let (flashes, before) = (r.joint.status()["flashes"].as_u64(), r.frames().0);
    let frame = YuvFrame { width: 1440, height: 1080, y: &r.y, y_stride: 1440, u: &r.c, v: &r.c, uv_stride: 720, uv_pixel_stride: 1 };
    for out in [vec![0.0; h::LEN], Vec::new()] {
        r.joint.frame(Seen { eye: B, n: None, t_ns: None, ts_ns: ts(B, 20), meta: FrameMeta::default(), out: &out, frame: &frame, parts: Parts::default(), doubt: None, shape: None });
    }
    assert_eq!((r.joint.status()["flashes"].as_u64(), r.frames().0), (flashes, before));
    // what waits at the end is not lost
    give(&mut r, A, 25);
    let (last, dir) = r.end();
    assert!(last.iter().any(|l| l.contains("5 by both phones, 6 by a alone, 0 by b alone")), "{last:?}");
    let _ = fs::remove_dir_all(&dir);
}

/// They contradict each other: the way so far tells, else the surface, else nobody.
#[test]
fn of_two_poses_apart_the_right_one_is_taken_or_none() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let mut r = start("apart", bench.clone(), None, When::Off);
    let sweep = Sweep::new(&bench, &mut Rand::new(9), 30.0, 40.0);
    let way = |t: i64| sweep.pose(t as f64 * 1e-9 - 3.0);
    let bad = Says::Pose(How::Map, [0.012, 0.0, 0.01], [3.0, -4.0, 5.0]);
    // at the very start nothing tells who is right
    r.feel(FLASH_NS, &way);
    r.flash(1, &way(FLASH_NS), [GOOD, bad], A);
    r.flush();
    assert_eq!((r.by("none"), r.frames().0), (1, 0));
    for n in 2..40 {
        r.feel(n * FLASH_NS, &way);
        r.flash(n, &way(n * FLASH_NS), [GOOD, GOOD], A);
    }
    // b's tracker jumps, then a's: the gyroscopes and the way so far know
    for (says, by, from, good, wrong) in [([GOOD, bad], "a", 40, A, B), ([bad, GOOD], "b", 50, B, A)] {
        for n in from..from + 10 {
            r.feel(n * FLASH_NS, &way);
            r.flash(n, &way(n * FLASH_NS), says, B);
        }
        assert_eq!(r.by(by), 10, "{by}: {}", r.joint.status());
        // the one that is wrong is not passed on
        let n = from + 9;
        let (pose, off) = r.joint.from_the_other(wrong, n).unwrap();
        assert!(norm(sub(pose.to_board(r.bench.eye_of(wrong, &way(n * FLASH_NS)).to_cam(TARGET)), TARGET)) < 0.6 && off < 1.0);
        assert!(r.joint.from_the_other(good, n).is_none() && r.joint.from_the_other(wrong, n + 1).is_none());
    }
    // after a second without a flash nobody knows the way, but the line lies on the surface by one of them only
    let rig = way(35 * FLASH_NS);
    let before = r.frames().0;
    r.flash(80, &rig, [bad, GOOD], A);
    assert_eq!((r.by("b"), r.frames().0), (11, before + 1), "{}", r.joint.status());
    // both are wrong: by neither does the line lie on the surface, and for long that is said
    let worse = Says::Pose(How::Map, [-0.012, 0.01, 0.0], [-4.0, 3.0, -6.0]);
    let times = AT_ODDS as i64 + 5;
    for i in 0..times {
        r.flash(200 + 20 * i, &rig, [bad, worse], A);
    }
    assert_eq!((r.by("none"), r.frames().0), (1 + times as u64, before + 1));
    let said = r.joint.said();
    assert!(said.len() == 1 && said[0].starts_with("The two phones do not agree where they are"), "{said:?}");
    assert_eq!(r.joint.status()["problem"], json!(said[0]), "for as long as it is so a program that watches is told");
    let (_, dir) = r.end();
    let lines = log_of(&dir);
    let l = &lines[44];
    assert!(l["by"] == "a" && l["apart_mm"].as_f64().unwrap() > 5.0 && l["points"][1].as_u64().unwrap() > 50, "b's points go by a's pose: {l}");
    let l = lines.last().unwrap();
    assert!(l["by"].is_null() && l["r"].is_null() && l["points"] == json!([0, 0]) && l["how"] == json!(["map", "map"]), "{l}");
    let _ = fs::remove_dir_all(&dir);
}

/// The tracker of b has jumped, and a frame of a is lost now and then: that hands the rig to b neither while the two are known to
/// contradict each other, nor in the very flash b jumps in; until they agree again, or the board gives b its place.
#[test]
fn a_lost_frame_does_not_hand_the_rig_to_the_phone_that_is_wrong() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let mut r = start("lone", bench.clone(), None, When::Off);
    let sweep = Sweep::new(&bench, &mut Rand::new(9), 30.0, 40.0);
    // over the same 24 mm again and again, two seconds each time
    let way = |t: i64| sweep.pose(0.3 - 0.3 * (3.0 * t as f64 * 1e-9).cos());
    let bad = |how: How| Says::Pose(how, [0.012, 0.0, 0.01], [3.0, -4.0, 5.0]);
    let (map, board) = (bad(How::Map), Says::Pose(How::Board, [0.0; 3], [0.0; 3]));
    let run = |r: &mut Run, n: std::ops::Range<i64>, says: [Says; 2]| {
        for n in n {
            r.feel(n * FLASH_NS, &way);
            r.flash(n, &way(n * FLASH_NS), says, A);
        }
        r.flush();
    };
    let by = |r: &Run| ["ab", "a", "b", "none"].map(|w| r.by(w));
    run(&mut r, 1..30, [GOOD, GOOD]);
    // it jumps while a's frame is missing: a leap from the way, and the way is still a's in the next flash
    run(&mut r, 30..31, [Says::Nothing, map]);
    assert_eq!(by(&r), [29, 0, 0, 1]);
    run(&mut r, 31..36, [GOOD, map]);
    assert_eq!(by(&r), [29, 5, 0, 1]);
    // it is known to be wrong: alone it says nothing, however long
    run(&mut r, 36..46, [Says::Nothing, map]);
    assert_eq!(by(&r), [29, 5, 0, 11]);
    assert!(r.joint.from_the_other(A, 45).is_none());
    let frames = r.frames().0;
    run(&mut r, 46..50, [GOOD, map]);
    assert_eq!((by(&r), r.frames().0), ([29, 9, 0, 11], frames + 4), "{}", r.joint.status());
    // nor when it comes too late to be joined
    let rig = way(50 * FLASH_NS);
    let sees = r.bench.flash(&rig, &mut Rand::new(1));
    for n in 50..53 {
        r.give(A, n, &rig, &sees[A], GOOD, Parts::default(), None);
    }
    let frames = r.frames().0;
    r.give(B, 50, &rig, &sees[B], map, Parts::default(), None);
    assert_eq!((r.joint.status()["late"].as_u64(), r.frames().0), (Some(1), frames));
    r.flush();
    // for long: a person is told whom to help
    run(&mut r, 60..60 + AT_ODDS as i64, [Says::Lost, map]);
    let said = r.joint.said();
    assert!(said.len() == 1 && said[0].starts_with("Phone b was wrong about where it is, and phone a does not know") && said[0].ends_with("Show phone b the board."), "{said:?}");
    assert_eq!(r.joint.status()["problem"], json!(said[0]));
    // the board is seen by b: that is believed at once, and after a while its map again
    let was = by(&r);
    run(&mut r, 110..110 + BOARD_SAYS as i64, [Says::Lost, board]);
    run(&mut r, 120..124, [Says::Lost, GOOD]);
    assert_eq!(by(&r), [was[0], was[1], was[2] + BOARD_SAYS as u64 + 4, was[3]]);
    assert!(r.joint.status()["problem"].is_null());
    // or the two agree again
    run(&mut r, 130..134, [GOOD, GOOD]);
    run(&mut r, 134..136, [GOOD, map]);
    run(&mut r, 136..138, [GOOD, GOOD]);
    let was = by(&r);
    run(&mut r, 138..140, [Says::Nothing, GOOD]);
    assert_eq!(by(&r)[2], was[2] + 2, "{}", r.joint.status());
    let (_, dir) = r.end();
    let _ = fs::remove_dir_all(&dir);
}

/// Before the clocks are known b's frames have a place on none but its own: the way that begins after them is followed all the same.
#[test]
fn frames_from_before_the_clocks_are_known_do_not_lead_the_way_astray() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let mut r = start("early", bench.clone(), None, When::Off);
    let sweep = Sweep::new(&bench, &mut Rand::new(9), 30.0, 40.0);
    let way = |t: i64| sweep.pose(t as f64 * 1e-9 - 3.0);
    let bad = Says::Pose(How::Map, [0.012, 0.0, 0.01], [3.0, -4.0, 5.0]);
    // no line is seen: of two poses apart only the way so far can tell which is right
    let flash = |r: &mut Run, n: i64, known: bool, says: [Says; 2]| {
        let rig = way(n * FLASH_NS);
        r.feel(n * FLASH_NS, &way);
        let mut sees = r.bench.flash(&rig, &mut r.r);
        for eye in [A, B] {
            sees[eye].line.clear();
            r.unknown = !known;
            r.give(eye, n, &rig, &sees[eye], says[eye], Parts::default(), None);
        }
        r.unknown = false;
    };
    for n in 1..10 {
        flash(&mut r, n, false, [GOOD, GOOD]);
    }
    for n in 10..30 {
        flash(&mut r, n, true, [GOOD, GOOD]);
    }
    for n in 30..40 {
        flash(&mut r, n, true, [GOOD, bad]);
    }
    r.flush();
    assert_eq!((r.by("ab"), r.by("a"), r.by("none")), (20, 10, 0), "{}", r.joint.status());
    let (_, dir) = r.end();
    let _ = fs::remove_dir_all(&dir);
}

/// A frame whose flash is not known has its moment by the phone's clock; before that is known it has none.
#[test]
fn a_frame_without_a_flash_is_put_where_it_was_in_time() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let (dir, engines, config) = folders("dark", &bench);
    let mut r = start("dark-says", bench.clone(), None, When::Off);
    let o = Options { rig: bench.rig(), adjust: When::Off, wait: true };
    let mut w = Worker::new(&o, &dir.join("joint"), engines, [&config, &config], Arc::default()).unwrap();
    let rig = bench.looking(TARGET, 40.0, 60.0, 0.0);
    let sees = bench.flash(&rig, &mut Rand::new(1));
    let mut give = |w: &mut Worker, eye: usize, n: i64, known: bool| {
        let mut parts = Parts::default();
        let out = r.result(eye, &rig, &sees[eye], GOOD, &mut parts).unwrap();
        let planes = Some(Planes { w: 1440, h: 1080, y: vec![90; 1440 * 1080], u: vec![128; 720 * 540], v: vec![128; 720 * 540] });
        w.frame(Given { eye, n: known.then_some(n), t_ns: known.then_some(n * FLASH_NS), ts_ns: ts(eye, n), meta: meta(known), out, planes, parts, doubt: None, shape: None });
        w.settle(None);
    };
    // b's clock is seven seconds ahead, and nobody knows it yet
    give(&mut w, B, 1, false);
    assert_eq!((w.way.since(), w.scan.shots.len(), w.ahead[B]), (None, 0, None));
    give(&mut w, A, 2, true);
    give(&mut w, B, 2, true);
    assert_eq!((w.way.since(), w.scan.shots.len(), w.ahead), (Some(2 * FLASH_NS), 1, [Some(0), Some(AHEAD_NS[B])]));
    // the middle of what its middle row was open for: 47.8 ms after the frame's own time, and the flash was 40 after
    for (eye, n) in [(B, 3), (A, 4)] {
        give(&mut w, eye, n, false);
        let at = w.scan.shots.last().unwrap().shot.t_ns - n * FLASH_NS;
        assert!((at - 7_825_000).abs() < 100_000, "{eye} {n}: {at}");
        assert_eq!(w.way.since(), Some(w.scan.shots.last().unwrap().shot.t_ns));
    }
    let _ = (fs::remove_dir_all(&dir), fs::remove_dir_all(&r.end().1));
}

/// What a phone says once goes with a frame: it is heard when the frame is not looked at, and after the flashes that waited then.
#[test]
fn what_is_told_once_is_heard_whatever_becomes_of_its_frame() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let rig = bench.looking(TARGET, 10.0, 60.0, 0.0);
    let sees = bench.flash(&rig, &mut Rand::new(5));
    let moved = |r: &Run| r.joint.said().iter().filter(|s| s.contains("the board was moved")).count();
    let ten = |r: &mut Run| {
        for n in 1..11 {
            r.flash(n, &rig, [GOOD, GOOD], A);
        }
        r.flush();
        assert_eq!(r.frames().0, 10);
    };
    // it is too far behind to look at b's frame
    let mut r = start("drowned", bench.clone(), None, When::Off);
    ten(&mut r);
    r.joint.wait = false;
    r.joint.shared.behind.fetch_add(DROWNED + 1, Ordering::Relaxed);
    r.give(B, 11, &rig, &sees[B], GOOD, Parts::default(), Some(ts(B, 6)));
    r.joint.shared.behind.fetch_sub(DROWNED + 1, Ordering::Relaxed);
    r.flush();
    assert_eq!((moved(&r), r.frames().0, r.joint.status()["left_out"].as_u64()), (1, 6, Some(1)));
    // a part that is laid, too
    r.joint.wait = true;
    r.command(cmd::CLOUD_CLEAR, "", "");
    for n in 20..25 {
        r.flash(n, &rig, [Says::Lost, Says::Part(1)], A);
    }
    r.command(cmd::EXPORT_PLY, "x.ply", "no");
    assert_eq!(r.frames(), (0, 5));
    r.joint.wait = false;
    r.joint.shared.behind.fetch_add(DROWNED + 1, Ordering::Relaxed);
    let laid = Parts { joined: vec![Joined { part: 1, by: r.parts }], ..Parts::default() };
    r.give(B, 25, &rig, &sees[B], GOOD, laid, None);
    r.joint.shared.behind.fetch_sub(DROWNED + 1, Ordering::Relaxed);
    r.flush();
    assert_eq!(r.frames(), (5, 0));
    let _ = fs::remove_dir_all(&r.end().1);

    // of a frame without a flash: a's flash 11 still waits for b, and was before it
    let mut r = start("dark-doubt", bench, None, When::Off);
    ten(&mut r);
    r.give(A, 11, &rig, &sees[A], GOOD, Parts::default(), None);
    r.give_as(None, A, 12, &rig, &sees[A], Says::Lost, Parts::default(), Some(ts(A, 6)));
    r.flush();
    assert_eq!((moved(&r), r.frames().0), (1, 6));
    let _ = fs::remove_dir_all(&r.end().1);
}

/// The pictures come at half the size the lenses were calibrated on: the line both see is on its plane all the same.
#[test]
fn smaller_pictures_are_measured_by_their_own_size() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let mut r = start("small", bench.clone(), None, When::Off);
    r.size = 0.5;
    for n in 1..9 {
        let rig = bench.looking(TARGET, 40.0 * n as f64, 60.0, 0.0);
        r.flash(n, &rig, [GOOD, GOOD], A);
    }
    let (_, dir) = r.end();
    let lines = log_of(&dir);
    assert_eq!(lines.len(), 8);
    for l in &lines {
        let line = &l["line"];
        assert!(line["points"].as_u64().unwrap() > 150 && line["off_mm"].as_f64().unwrap().abs() < 0.05, "{l}");
    }
    // from some sides the line is beside the part
    assert!([0, 1].iter().all(|i| lines.iter().map(|l| l["points"][i].as_u64().unwrap()).sum::<u64>() > 300), "{lines:?}");
    let _ = fs::remove_dir_all(&dir);
}

/// A phone in a part of the way that is laid nowhere: the other tells where it is, or it is kept until one of the parts is laid.
#[test]
fn a_part_of_the_way_goes_in_with_the_other_phone_or_once_it_is_laid() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let mut r = start("parts", bench.clone(), None, When::Off);
    let sweep = Sweep::new(&bench, &mut Rand::new(3), 100.0, 30.0);
    let way = |t: i64| sweep.pose(t as f64 * 1e-9 - 2.0);
    let run = |r: &mut Run, from: i64, to: i64, says: [Says; 2]| {
        for n in from..to {
            r.feel(n * FLASH_NS, &way);
            r.flash(n, &way(n * FLASH_NS), says, A);
        }
        r.flush();
    };
    run(&mut r, 1, 5, [GOOD, GOOD]);
    let points = |r: &Run| [0, 1].map(|i| r.joint.status()["points"][i].as_u64().unwrap());
    let was = points(&r);
    // a is lost and begins anew, b knows the way: a's points go by b's pose
    run(&mut r, 5, 10, [Says::Part(3), GOOD]);
    let now = points(&r);
    assert!(now[0] > was[0] + 300 && now[1] > was[1] + 300 && r.by("b") == 5, "{was:?} {now:?}");
    // lost altogether: the other goes on alone
    run(&mut r, 10, 12, [Says::Lost, GOOD]);
    assert_eq!((points(&r)[0], r.by("b")), (now[0], 7));
    // now neither knows: both are kept aside, each in its own frame, and those only one of them sees
    run(&mut r, 12, 20, [Says::Part(3), Says::Part(1)]);
    run(&mut r, 20, 24, [Says::Nothing, Says::Part(1)]);
    run(&mut r, 24, 27, [Says::Part(4), Says::Lost]);
    // an export works off all that waits for the gyroscopes
    let settled = |r: &mut Run| drop(r.command(cmd::EXPORT_PLY, "x.ply", "no"));
    settled(&mut r);
    assert_eq!(r.frames().1, 15);
    // b's is laid: with it all that b saw of it goes in, where it belongs in time
    let by = r.parts;
    let rig = way(27 * FLASH_NS);
    let sees = r.bench.flash(&rig, &mut Rand::new(5));
    let (parts, before) = (Parts { joined: vec![Joined { part: 1, by }], ..Parts::default() }, r.frames().0);
    r.give(A, 27, &rig, &sees[A], GOOD, Parts::default(), None);
    r.give(B, 27, &rig, &sees[B], GOOD, parts, None);
    settled(&mut r);
    assert_eq!(r.frames(), (before + 13, 3));
    // a's fourth part is given up
    r.give(A, 28, &rig, &sees[A], GOOD, Parts { given_up: true, ..Parts::default() }, None);
    r.give(B, 28, &rig, &sees[B], GOOD, Parts::default(), None);
    settled(&mut r);
    assert_eq!(r.frames(), (before + 14, 0));
    // what was kept lies on the part like the rest
    let (rms, n) = off(&r.dir.join("joint/exports/x_adjusted.ply"), Part::Mixed);
    eprintln!("with parts laid later: {n} points, {rms:.3} mm off the part");
    assert!(rms < 0.45 && n > 500, "{rms} {n}");
    let (_, dir) = r.end();
    let _ = fs::remove_dir_all(&dir);
}

/// The board is moved: what one of them says of that holds for both, and the other's map is not asked until it knows it too.
#[test]
fn the_board_moved_for_one_is_moved_for_both() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let mut r = start("doubt", bench.clone(), None, When::Off);
    let rig = bench.looking(TARGET, 10.0, 60.0, 0.0);
    // turned by hand: where the board is now for b, and by a's old map still is not
    let turned = off_by(&rig, [0.0, 0.0, 0.3], [30.0, 0.0, 0.0], TARGET);
    let still = |_: i64| rig;
    r.open("s");
    for n in 1..30 {
        r.feel(n * FLASH_NS, &still);
        r.flash(n, &rig, [GOOD, GOOD], A);
    }
    let sees = [r.bench.flash(&rig, &mut Rand::new(5)), r.bench.flash(&turned, &mut Rand::new(6))];
    let since = ts(B, 20);
    r.give(A, 30, &rig, &sees[0][A], GOOD, Parts::default(), None);
    r.give(B, 30, &turned, &sees[1][B], Says::Pose(How::Board, [0.0; 3], [0.0; 3]), Parts::default(), Some(since));
    let s = r.joint.said();
    assert!(s.len() == 1 && s[0].contains("the board was moved: the ") && s[0].contains("20 are kept"), "{s:?}");
    assert_eq!(r.frames().0, 20);
    // a goes on by its old map: it is not asked, and alone it has no pose at all
    for n in 31..36 {
        r.give(A, n, &rig, &sees[0][A], GOOD, Parts::default(), None);
        r.give(B, n, &turned, &sees[1][B], GOOD, Parts::default(), None);
    }
    r.joint.gone(B);
    let none = r.by("none");
    r.give(A, 36, &rig, &sees[0][A], GOOD, Parts::default(), None);
    r.joint.back(B);
    assert_eq!((r.by("b"), r.by("none")), (5, none + 1), "{}", r.joint.status());
    // it finds the board in its new place, and is one of two again
    for n in 37..40 {
        r.give(A, n, &turned, &sees[1][A], GOOD, Parts::default(), None);
        r.give(B, n, &turned, &sees[1][B], GOOD, Parts::default(), None);
    }
    assert_eq!(r.by("ab"), 29 + 3, "{}", r.joint.status());
    let (_, dir) = r.end();
    let _ = fs::remove_dir_all(&dir);
}

/// A mount that is not as it was calibrated: the person is told, once, and the status says so.
#[test]
fn a_mount_that_moved_is_told_to_the_person() {
    let bench = Bench::new(Layout::Upright, Part::Mixed);
    let there = bench.clone().b_moved([0.0025, 0.0, 0.0], [0.0; 3]);
    let mut r = start("watch", bench, Some(there), When::Off);
    let mut hand = Rand::new(2);
    for i in 0..160i64 {
        let rig = r.bench.looking(add(TARGET, hand.vec(15.0)), 40.0 * i as f64, hand.within(50.0, 70.0), 0.0);
        r.flash(1 + 5 * i, &rig, [GOOD, GOOD], A);
    }
    let (said, s) = (r.joint.said(), r.joint.status());
    assert!(said.len() == 1 && said[0].contains("moved on the mount since the calibration") && said[0].ends_with("Calibrate again."), "{said:?}");
    assert!(s["mount"]["state"] == "moved" && s["mount"]["scan_off_mm"].as_f64().unwrap() > s["mount"]["limit_mm"].as_f64().unwrap(), "{s}");
    // as long as it is so it can be read what is wrong
    assert!(s["watch"].as_str().unwrap().contains("Calibrate again."), "{s}");
    let (_, dir) = r.end();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_pair_that_is_not_this_one_is_refused() {
    let bench = Bench::new(Layout::Upright, Part::Plain);
    let r = start("refused", bench.clone(), None, When::Off);
    let config = json!({"camera": {"id": "0", "timestamp_source": "realtime"}});
    let engines = [r.dir.join("a.engine"), r.dir.join("b.engine")];
    let new = |rig: Rig, engines: [PathBuf; 2]| Joint::new(Options { rig, adjust: When::Off, wait: true }, &r.dir.join("again"), engines, [&config, &config]).map(|j| j.close());
    assert_eq!(new(bench.rig(), engines.clone()), Ok(vec![]));
    let mut other = bench.clone();
    other.k[B].fx = 1050.0;
    let why = new(other.rig(), engines.clone()).unwrap_err();
    assert!(why.starts_with("phone b: its camera calibration is not the one"), "{why}");
    let why = new(bench.rig(), [engines[0].clone(), r.dir.join("nothing")]).unwrap_err();
    assert!(why.starts_with("phone b: no camera calibration"), "{why}");
    // the same plane with its normal to the other side, as an engine writes it, is the same
    let (n, d) = bench.rig().plane_of(B).unwrap();
    config::save_plane(&engines[1], "0", &SavedPlane { n: scale(n, -1.0), d: -d, k: Some(bench.k[B]) }, 0.1, 10).unwrap();
    assert_eq!(new(bench.rig(), engines.clone()), Ok(vec![]));
    // another plane than the pair's in a folder: the pair's is used, and that is said
    let (n, d) = bench.rig().plane_of(A).unwrap();
    config::save_plane(&engines[0], "0", &SavedPlane { n, d: d + 1.0, k: Some(bench.k[A]) }, 0.1, 10).unwrap();
    let said = new(bench.rig(), engines).unwrap();
    assert!(said.len() == 1 && said[0].starts_with("phone a: the laser plane in its folder is not the pair's"), "{said:?}");
    let (_, dir) = r.end();
    let _ = fs::remove_dir_all(&dir);
}
