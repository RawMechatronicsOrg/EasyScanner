//! The rolling shutter end to end: frames rendered as a phone's camera reads
//! them out while it moves — each row from the pose of its own time, blurred
//! over its exposure (`synth::Renderer::render_moving`) — fed to the engine
//! with and without their capture metadata, and the scan, the camera and the
//! laser plane measured against the truth.
//!
//! The numbers they print are the ones `android/README.md` quotes.
//!
//! Each test renders its own frames: a run takes seconds in a release build,
//! minutes in a debug one.

use std::f64::consts::TAU;
use std::path::PathBuf;

use scan_algo::config::{self, SavedPlane};
use scan_algo::geom::{M3, Pose, V3, add, dot, mat_mul, mat_vec, norm, normalize, quat_from_mat, rodrigues, scale, sub, transpose};
use scan_algo::imu::{IMU_CALIB_FILE, ImuCalib, ImuState, KIND_GYRO, SOURCE_REALTIME, q_log, save_imu_calib};
use scan_algo::rolling::{FrameMeta, Motion, pose_after};

use crate::engine::{Engine, cmd};
use crate::frame_out::{ev, h};
use crate::synth::{Block, FRAME_NS, H, Renderer, Shutter, Yuv, W, pose, spec, truth_k, truth_plane, viewpoints};

const BLOCK: Block = Block { x: [117.0, 171.0], y: [117.0, 171.0], height_mm: 40.0 };
/// The IMU on its side under the camera, as on a phone.
const R_CI: M3 = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
/// A phone's readout: the last row starts 30 ms after the first.
const SKEW_NS: i64 = 30_000_000;
const T0: i64 = 50_000_000_000;
const GYRO_NS: i64 = 2_000_000;

fn test_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("easyscanner-rolling-{}", std::process::id())).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Which frames come with their exposure, skew and duration.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Given {
    Never,
    Always,
    /// Every other frame, the first included.
    EveryOther,
    /// All but the first few: the phone's first frames can reach the engine
    /// before their capture result.
    After(usize),
}

impl Given {
    fn to(self, frame: usize) -> bool {
        match self {
            Given::Never => false,
            Given::Always => true,
            Given::EveryOther => frame.is_multiple_of(2),
            Given::After(n) => frame >= n,
        }
    }
}

/// The gyroscope's calibration in the engine's folder.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Gyro {
    /// No gyroscope: the pose track alone.
    Off,
    /// Solved with the frames' exposure known: both offsets.
    Both,
    /// Solved on sensor timestamps without the frames' exposure (a phone
    /// before the metadata): the offset on those alone.
    SensorOnly,
}

/// How a run feeds the engine.
#[derive(Clone, Copy, Debug)]
struct Variant {
    name: &'static str,
    meta: Given,
    /// `rolling_shutter.correct`.
    correct: bool,
    gyro: Gyro,
}

const VARIANTS: [Variant; 4] = [
    Variant { name: "no metadata", meta: Given::Never, correct: true, gyro: Gyro::Both },
    Variant { name: "metadata, uncorrected, gyro", meta: Given::Always, correct: false, gyro: Gyro::Both },
    Variant { name: "metadata, corrected, gyro", meta: Given::Always, correct: true, gyro: Gyro::Both },
    Variant { name: "metadata, corrected, pose track", meta: Given::Always, correct: true, gyro: Gyro::Off },
];

/// An engine with the true camera, the true laser plane saved when `plane`,
/// and the gyro's calibration as `gyro` says — with the offsets the
/// synthetic gyro, on the camera's clock, has: none on mid-exposure times
/// and `sensor_ms` on sensor timestamps (the time from a frame's timestamp
/// to its board's mid-exposure); and its folder.
fn engine(name: &str, gate: serde_json::Value, correct: bool, gyro: Gyro, plane: bool, sensor_ms: f64) -> (Engine, PathBuf) {
    let k = truth_k();
    let dir = test_dir(name);
    let (n, d) = truth_plane();
    if plane {
        config::save_plane(&dir, "test", &SavedPlane { n, d, k: Some(k) }, 0.1, 100).unwrap();
    }
    if gyro != Gyro::Off {
        let calib = ImuCalib {
            q_ci_wxyz: quat_from_mat(&R_CI),
            offset_ms: sensor_ms,
            gyro_bias_rad_s: [0.0; 3],
            rms_deg: 0.2,
            pairs: 60,
            spread_deg: [6.0, 4.0, 2.0],
            timestamp_source: SOURCE_REALTIME.into(),
            saved_unix_s: None,
            mid_exposure_offset_ms: (gyro == Gyro::Both).then_some(0.0),
        };
        save_imu_calib(&dir, "test", &calib).unwrap();
    }
    let cfg = serde_json::json!({
        "camera": {"id": "test", "timestamp_source": SOURCE_REALTIME,
            "guess": {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "dist": [0, 0, 0, 0, 0], "width": k.width, "height": k.height}},
        "gate": gate,
        "rolling_shutter": {"correct": correct},
    });
    (Engine::with_config(dir.clone(), &cfg.to_string()).unwrap(), dir)
}

/// The gyro's samples of a camera turning at `omega(t)` (camera frame,
/// rad/s; `t` ns on the camera clock, which is the IMU's), from `from` to
/// `to`.
fn gyro(e: &mut Engine, omega: &dyn Fn(i64) -> V3, from: &mut i64, to: i64) {
    let (mut ts, mut xyz) = (Vec::new(), Vec::new());
    while *from <= to {
        let w = mat_vec(&transpose(&R_CI), omega(*from));
        ts.push(*from);
        xyz.extend(w.map(|c| c as f32));
        *from += GYRO_NS;
    }
    e.imu_samples(KIND_GYRO, &ts, &xyz);
}

/// The middle of the rows the board's inner corners fall on, seen from `p`.
fn board_row(p: &Pose) -> f64 {
    let (k, b) = (truth_k(), spec());
    let rows: Vec<f64> = (1..b.squares_x)
        .flat_map(|i| (1..b.squares_y).map(move |j| [i as f64 * b.square_mm as f64, j as f64 * b.square_mm as f64, 0.0]))
        .filter_map(|x| k.project(p.to_cam(x)))
        .filter(|q| (0.0..W as f64).contains(&q[0]) && (0.0..H as f64).contains(&q[1]))
        .map(|q| q[1])
        .collect();
    rows.iter().sum::<f64>() / rows.len().max(1) as f64
}

/// A hand sweeping the phone to and fro over the block: the camera turns
/// about a fixed axis of its own and slides sideways, both sinusoidally,
/// at their fastest (`turn`, rad/s; `speed`, mm/s) as they pass `base`.
struct Sweep {
    base: Pose,
    axis: V3,
    turn: f64,
    slide: V3,
    speed: f64,
    period_s: f64,
}

impl Sweep {
    fn new(turn_deg_s: f64, speed_mm_s: f64) -> Sweep {
        // the stripe crosses the middle of the block's top at the base pose (replay_e2e's scan views)
        let (n, d) = truth_plane();
        let r = pose(440.0, 0.42, 0.08, 0.1, [0.0, 0.0]).r;
        let top = mat_vec(&r, [0.0, 0.0, -BLOCK.height_mm]);
        let x = (d - n[2] * 440.0 - dot(n, top)) / n[0];
        let base = pose(440.0, 0.42, 0.08, 0.1, [x, 0.0]);
        let slide = mat_vec(&transpose(&base.r), [1.0, 0.0, 0.0]);
        Sweep { base, axis: normalize([0.2, 1.0, 0.1]).unwrap(), turn: turn_deg_s.to_radians(), slide, speed: speed_mm_s, period_s: 1.2 }
    }

    /// (∫ of the rate's shape, the shape) at `s` seconds: the motion is the
    /// peak rate times `cos(ωs)`.
    fn shape(&self, s: f64) -> (f64, f64) {
        let w = TAU / self.period_s;
        ((w * s).sin() / w, (w * s).cos())
    }

    fn pose(&self, t_ns: i64) -> Pose {
        let (i, _) = self.shape((t_ns - T0) as f64 * 1e-9);
        let r_bc = mat_mul(&transpose(&self.base.r), &rodrigues(scale(self.axis, self.turn * i)));
        let r = transpose(&r_bc);
        let c = add(self.base.camera_position(), scale(self.slide, self.speed * i));
        Pose { r, t: scale(mat_vec(&r, c), -1.0) }
    }

    fn omega(&self, t_ns: i64) -> V3 {
        scale(self.axis, self.turn * self.shape((t_ns - T0) as f64 * 1e-9).1)
    }
}

/// What a run measured.
#[derive(Debug, Default)]
struct Measured {
    /// Frames posed, accepted by the gate, refused for blur, and that passed
    /// every check but the blur (accepted, recovering or blurred: blur is the
    /// gate's last check).
    posed: usize,
    accepted: usize,
    blurred: usize,
    left: usize,
    /// Frames the gyroscope was calibrated on; `imu_calib.json` saved anew
    /// (`IMU_CALIB_SAVED`), or changed on disk by the end.
    gyro_calibrated: usize,
    gyro_saved: usize,
    gyro_file_changed: bool,
    /// The camera's centre against the truth at the board's own moment and
    /// at the sensor timestamp (rms, mm).
    cam_rms: f64,
    cam_rms_at_ts: f64,
    /// Points on the block's top (more than 1.5 mm inside its outline), their
    /// height error (rms, worst, mm) and the share of all points off the top.
    points: usize,
    top_rms: f64,
    top_worst: f64,
    off_top: f64,
}

fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// What a phone would report of frames taken through `sh`.
fn reported(sh: Shutter) -> FrameMeta {
    FrameMeta { exposure_ns: Some(sh.exposure_ns), skew_ns: Some(sh.skew_ns), duration_ns: Some(FRAME_NS), ..FrameMeta::default() }
}

/// The middle of image row `y`'s exposure through the shutter `sh` (the
/// truth, whatever the frame's metadata claims).
fn true_row_time(sh: Shutter, ts: i64, y: f64) -> i64 {
    let row = if sh.reversed { H as f64 - 1.0 - y } else { y };
    ts + sh.exposure_ns / 2 + (sh.skew_ns as f64 * (row + 0.5) / H as f64).round() as i64
}

/// The sweep's frames, taken through the shutter `sh`, through an engine fed
/// as `v` says with `meta` as the frames' metadata; `gate` is the
/// configuration's `gate` section.
fn scan(frames: &[(i64, Yuv)], sw: &Sweep, sh: Shutter, meta: FrameMeta, v: Variant, gate: serde_json::Value) -> Measured {
    let name = format!("scan-{}-{}-{}-{:?}-{}-{}", sh.exposure_ns, sh.skew_ns, sh.reversed, meta.skew_ns, frames[0].1.w, v.name.replace([' ', ','], ""));
    // the board in the middle of the frame, on average
    let sensor_ms = (true_row_time(sh, 0, 0.5 * H as f64 - 0.5)) as f64 * 1e-6;
    let (mut e, dir) = engine(&name, gate, v.correct, v.gyro, true, sensor_ms);
    let file = std::fs::read(dir.join(IMU_CALIB_FILE)).ok();
    assert_eq!(e.command(cmd::SCAN_START, ""), "scanning…");
    let mut next = frames[0].0 - 500_000_000;
    let mut m = Measured::default();
    let (mut cam, mut cam_ts) = (Vec::new(), Vec::new());
    for (i, (ts, yuv)) in frames.iter().enumerate() {
        if v.gyro != Gyro::Off {
            gyro(&mut e, &|t| sw.omega(t), &mut next, ts + 60_000_000);
        }
        let given = if v.meta.to(i) { meta } else { FrameMeta::default() };
        let out = e.process_with(&yuv.frame(), *ts, &given, "analysis").unwrap().to_vec();
        e.clear_events();
        m.gyro_calibrated += (out[h::IMU_STATE] == ImuState::Calibrated as i32 as f32) as usize;
        m.gyro_saved += (out[h::EVENTS] as u32 & ev::IMU_CALIB_SAVED != 0) as usize;
        if out[h::DETECTED] != 1.0 {
            continue;
        }
        m.posed += 1;
        m.accepted += (out[h::GATE_REASON] == 0.0) as usize;
        m.blurred += (out[h::GATE_REASON] == 14.0) as usize;
        m.left += [0.0, 11.0, 14.0].contains(&out[h::GATE_REASON]) as usize;
        let got = [out[h::CAM_X] as f64, out[h::CAM_Y] as f64, out[h::CAM_Z] as f64];
        let mid = true_row_time(sh, *ts, 0.5 * H as f64);
        let t_board = true_row_time(sh, *ts, board_row(&sw.pose(mid)));
        cam.push(norm(sub(got, sw.pose(t_board).camera_position())));
        cam_ts.push(norm(sub(got, sw.pose(*ts).camera_position())));
    }
    m.gyro_file_changed = std::fs::read(dir.join(IMU_CALIB_FILE)).ok() != file;
    m.cam_rms = rms(&cam);
    m.cam_rms_at_ts = rms(&cam_ts);
    let mut dz = Vec::new();
    let pts = e.cloud().points();
    for p in pts {
        let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
        let inside = (BLOCK.x[0] + 1.5..=BLOCK.x[1] - 1.5).contains(&x) && (BLOCK.y[0] + 1.5..=BLOCK.y[1] - 1.5).contains(&y);
        if inside {
            // the top is at board z = −height, the camera's side
            dz.push(-z - BLOCK.height_mm);
        }
    }
    m.points = dz.len();
    m.top_rms = rms(&dz);
    m.top_worst = dz.iter().fold(0.0f64, |a, d| a.max(d.abs()));
    m.off_top = 1.0 - dz.len() as f64 / pts.len().max(1) as f64;
    m
}

/// A phone's rolling shutter: `exposure_ns`, read out over 30 ms from the image's first row.
fn rolling(exposure_ns: i64) -> Shutter {
    Shutter { exposure_ns, skew_ns: SKEW_NS, reversed: false }
}

/// Frames of `sw` at 30 fps through the shutter `sh`.
fn render(sw: &Sweep, sh: Shutter, n: usize) -> Vec<(i64, Yuv)> {
    render_at(sw, sh, n, W as u32)
}

/// [`render`] `width` pixels wide (4:3).
fn render_at(sw: &Sweep, sh: Shutter, n: usize, width: u32) -> Vec<(i64, Yuv)> {
    let r = Renderer::with_block(BLOCK);
    let k = truth_k().for_frame(width, width * 3 / 4);
    (0..n)
        .map(|i| {
            let ts = T0 + i as i64 * FRAME_NS;
            (ts, r.render_moving(&k, &|s| sw.pose(ts + (s * 1e9).round() as i64), Some(truth_plane()), sh))
        })
        .collect()
}

/// A scan swept at up to 30°/s and 100 mm/s, read out over 30 ms, at three
/// exposures: the block's top and the camera against the truth, with and
/// without the frames' metadata and the correction.
#[test]
fn the_rolling_shutter_correction_flattens_a_fast_sweep() {
    let sw = Sweep::new(30.0, 100.0);
    // everything the motion alone would refuse is let through: the runs are compared on the same frames
    let loose = serde_json::json!({"max_speed_mm_s": 1e4, "max_turn_deg_s": 1e4, "max_rot_disagree_deg": 10.0, "max_blur_px": 1e3, "max_reproj_px": 10.0, "max_jump_mm": 50.0});
    let mut table = Vec::new();
    for exposure_ns in [5_000_000, 10_000_000, 20_000_000] {
        let frames = render(&sw, rolling(exposure_ns), 80);
        let (sh, meta) = (rolling(exposure_ns), reported(rolling(exposure_ns)));
        let runs: Vec<(Variant, Measured)> = VARIANTS.iter().map(|&v| (v, scan(&frames, &sw, sh, meta, v, loose.clone()))).collect();
        // the blur gate at its default: the same frames through the default limit
        let gated = scan(&frames, &sw, sh, meta, VARIANTS[2], serde_json::json!({"max_speed_mm_s": 1e4, "max_turn_deg_s": 1e4, "max_rot_disagree_deg": 10.0, "max_reproj_px": 10.0, "max_jump_mm": 50.0}));
        for (v, m) in &runs {
            let line = format!(
                "exposure {:>2} ms, {:<32}: posed {:>2}, accepted {:>2}, camera {:.2} mm (at ts {:.2}), top {:>5} pts rms {:.2} mm worst {:.2} mm, off the top {:.1} %",
                exposure_ns / 1_000_000,
                v.name,
                m.posed,
                m.accepted,
                m.cam_rms,
                m.cam_rms_at_ts,
                m.points,
                m.top_rms,
                m.top_worst,
                100.0 * m.off_top
            );
            eprintln!("{line}");
            table.push(line);
        }
        eprintln!(
            "exposure {:>2} ms, blur limit 8 px: {} of {} posed frames refused as blurred, of {} that passed the other checks",
            exposure_ns / 1_000_000,
            gated.blurred,
            gated.posed,
            gated.left
        );
        let (none, off, on, track) = (&runs[0].1, &runs[1].1, &runs[2].1, &runs[3].1);
        // without the metadata, and with it but uncorrected, the engine runs as before it had any — the
        // gyroscope calibrated in both, on the offset each kind of frame time has
        assert_eq!((none.points, none.accepted), (off.points, off.accepted));
        assert_eq!((none.gyro_calibrated, off.gyro_calibrated), (frames.len(), frames.len()));
        assert!(runs.iter().all(|(_, m)| m.gyro_saved == 0 && !m.gyro_file_changed));
        if exposure_ns > 10_000_000 {
            // ~15 px of blur at 30°/s: the board's corners themselves give out, and the blur gate
            // refuses a good part of what is left
            assert!(gated.blurred * 3 >= gated.left && gated.blurred > 0, "{} of {} refused as blurred", gated.blurred, gated.left);
            continue;
        }
        assert!(on.points > 500 && off.points > 500, "{} and {} points on the top", on.points, off.points);
        // the correction: the camera nearer, the top flatter by far, with the gyro and with the pose track alone
        for (c, name) in [(on, "gyro"), (track, "pose track")] {
            assert!(c.cam_rms < 0.5 * off.cam_rms, "{name}: camera {:.2} mm corrected, {:.2} mm not", c.cam_rms, off.cam_rms);
            assert!(c.top_rms < 0.3 * off.top_rms, "{name}: top {:.2} mm corrected, {:.2} mm not", c.top_rms, off.top_rms);
            assert!(c.off_top < 0.5 * off.off_top, "{name}: {:.2} off the top corrected, {:.2} not", c.off_top, off.off_top);
        }
    }
}

/// The blur gate at its default limit, 8 px of a 1280-px frame, on a sweep
/// the speed gate lets through (8°/s, 30 mm/s): a short exposure is never
/// refused; a dim scene's 30 ms (up to ~10 px) only around the sweep's
/// fastest, where a run of blurred frames closes the gate for a few more,
/// and the scan of what it lets through is as good. The same frames
/// rendered half as wide are judged alike.
#[test]
fn the_blur_gate_refuses_only_what_blurs_beyond_its_limit() {
    let sw = Sweep::new(8.0, 30.0);
    let mut seen = Vec::new();
    for exposure_ns in [4_000_000, 30_000_000] {
        let (sh, meta) = (rolling(exposure_ns), reported(rolling(exposure_ns)));
        let frames = render(&sw, sh, 40);
        let m = scan(&frames, &sw, sh, meta, VARIANTS[2], serde_json::json!({}));
        let all = scan(&frames, &sw, sh, meta, VARIANTS[2], serde_json::json!({"max_blur_px": 1e3}));
        eprintln!(
            "8°/s, 30 mm/s, exposure {:>2} ms: {} of {} posed frames refused as blurred, {} accepted (without the blur gate {}); top {} pts rms {:.3} mm worst {:.2} mm (without {:.3}, {:.2})",
            exposure_ns / 1_000_000, m.blurred, m.posed, m.accepted, all.accepted, m.points, m.top_rms, m.top_worst, all.top_rms, all.top_worst
        );
        seen.push((m, all));
    }
    let ((short, _), (long, long_all)) = (&seen[0], &seen[1]);
    assert!(short.posed >= 38 && long.posed >= 38, "{} and {} posed", short.posed, long.posed);
    assert_eq!(short.blurred, 0, "a 4 ms exposure is refused");
    assert!(short.accepted >= 15, "{} accepted", short.accepted);
    // the long exposure: refused around the sweep's fastest only, the gate open for the rest
    assert!(long.blurred > 0 && long.blurred * 2 < long.posed, "{} of {} refused", long.blurred, long.posed);
    assert!(long.accepted * 3 >= long_all.accepted, "{} of {} accepted", long.accepted, long_all.accepted);
    assert!(long.top_rms < 0.15 && long.top_worst < 0.6, "{:.3} mm, worst {:.2} mm", long.top_rms, long.top_worst);
    // half as wide: half the pixels of blur, the same share of the image, the same verdicts
    let sh = rolling(30_000_000);
    let half = scan(&render_at(&sw, sh, 40, W as u32 / 2), &sw, sh, reported(sh), VARIANTS[2], serde_json::json!({}));
    eprintln!("8°/s, 30 mm/s, exposure 30 ms, 640 px wide: {} of {} posed frames refused as blurred, {} accepted", half.blurred, half.posed, half.accepted);
    assert!(half.posed >= 30 && half.blurred.abs_diff(long.blurred) <= 3, "{} refused at 640 px, {} at 1280", half.blurred, long.blurred);
}

/// The laser plane calibrated on frames taken while the phone turns at
/// `turn_deg_s`, with and without the correction: the plane's normal (deg)
/// and offset (mm) against the truth, `None` where it was never saved.
fn plane_on_turning_frames(turn_deg_s: f64) -> Vec<(&'static str, Option<(f64, f64)>)> {
    let k = truth_k();
    let (n_true, d_true) = truth_plane();
    let exposure_ns = 5_000_000;
    let views = viewpoints(40);
    // frame i: its middle row at the view's pose, turning about an axis of its own; 300 ms apart, so
    // the pose track gives no velocity, and the gyro slews from one to the next in between
    let gap = 300_000_000i64;
    let axes: Vec<V3> = (0..views.len())
        .map(|i| {
            let f = i as f64;
            normalize([(1.7 * f).sin(), (0.9 * f + 0.5).cos(), 0.3 * (2.3 * f).sin()]).unwrap()
        })
        .collect();
    let turn = turn_deg_s.to_radians();
    let mid = |i: usize| T0 + i as i64 * gap + exposure_ns / 2 + SKEW_NS / 2;
    let motion = |i: usize| Motion { omega: scale(axes[i], turn), velocity: [0.0; 3] };
    let pose_near = |i: usize, t: i64| pose_after(&views[i], &motion(i), (t - mid(i)) as f64 * 1e-9);
    let hold = 60_000_000i64;
    let slews: Vec<V3> = (0..views.len() - 1)
        .map(|i| {
            let (a, b) = (pose_near(i, mid(i) + hold), pose_near(i + 1, mid(i + 1) - hold));
            scale(q_log(quat_from_mat(&mat_mul(&a.r, &transpose(&b.r)))), 1e9 / (gap - 2 * hold) as f64)
        })
        .collect();
    let omega = |t: i64| {
        let i = (((t - mid(0)) as f64 / gap as f64).round().max(0.0) as usize).min(views.len() - 1);
        if (t - mid(i)).abs() <= hold || t < mid(0) {
            motion(i).omega
        } else {
            let j = if t > mid(i) { i } else { i - 1 };
            slews.get(j).copied().unwrap_or([0.0; 3])
        }
    };
    let r = Renderer::new();
    let sh = rolling(exposure_ns);
    let frames: Vec<(i64, Yuv)> = (0..views.len())
        .map(|i| {
            let ts = T0 + i as i64 * gap;
            (ts, r.render_moving(&k, &|s| pose_near(i, ts + (s * 1e9).round() as i64), Some((n_true, d_true)), sh))
        })
        .collect();
    let meta = FrameMeta { exposure_ns: Some(exposure_ns), skew_ns: Some(SKEW_NS), duration_ns: Some(FRAME_NS), ..FrameMeta::default() };
    let mut found = Vec::new();
    for (name, correct) in [("uncorrected", false), ("corrected", true)] {
        let (mut e, dir) = engine(&format!("plane-{turn_deg_s}-{name}"), serde_json::json!({}), correct, Gyro::Both, false, 20.0);
        e.command(cmd::PLANE_START, "");
        let mut next = T0 - 500_000_000;
        for (ts, yuv) in &frames {
            gyro(&mut e, &omega, &mut next, ts + 60_000_000);
            let out = e.process_with(&yuv.frame(), *ts, &meta, "analysis").unwrap().to_vec();
            e.clear_events();
            if out[h::EVENTS] as u32 & ev::PLANE_SAVED != 0 {
                break;
            }
        }
        let err = config::load_plane(&dir, "test").map(|p| (dot(p.n, n_true).abs().min(1.0).acos().to_degrees(), (p.d - d_true).abs()));
        match err {
            Some((ang, dd)) => eprintln!("laser plane on frames turning at {turn_deg_s}°/s, {name}: normal {ang:.3}° off, d {dd:.2} mm off"),
            None => eprintln!("laser plane on frames turning at {turn_deg_s}°/s, {name}: never saved: {}", e.messages()),
        }
        found.push((name, err));
    }
    found
}

#[test]
fn the_laser_plane_is_calibrated_on_turning_frames() {
    for turn in [10.0, 30.0] {
        let found = plane_on_turning_frames(turn);
        let (off, on) = (found[0].1, found[1].1);
        let (ang, dd) = on.unwrap_or_else(|| panic!("{turn}°/s: the corrected plane was never saved"));
        assert!(ang < 0.3 && dd < 1.0, "{turn}°/s, corrected: {ang:.3}°, {dd:.2} mm");
        // uncorrected, the poses are too poor to calibrate by, or the plane is worse
        if let Some((a, d)) = off {
            assert!(ang + dd / 10.0 < a + d / 10.0, "{turn}°/s: the correction made the plane worse");
        }
    }
}

/// The correction where the frames' metadata does not fit their images —
/// a global shutter with a 30 ms skew claimed, a readout running the other
/// way, a skew of 0 claimed for a rolling shutter, a camera that does not
/// move — and on a slow sweep, where the pose track's velocity is mostly
/// the poses' noise: corrected, with the gyroscope or the pose track alone,
/// the block's top and the camera are no worse than uncorrected. A pose
/// solved through a shutter that does not fit the board's image fits its
/// corners no better than the planar one, and is not taken.
#[test]
fn the_correction_is_not_taken_where_the_shutter_does_not_fit() {
    let loose = serde_json::json!({"max_speed_mm_s": 1e4, "max_turn_deg_s": 1e4, "max_rot_disagree_deg": 10.0, "max_blur_px": 1e3, "max_reproj_px": 10.0, "max_jump_mm": 50.0});
    let exposure_ns = 5_000_000;
    let global = Shutter { skew_ns: 0, ..rolling(exposure_ns) };
    let reversed = Shutter { reversed: true, ..rolling(exposure_ns) };
    let claimed = reported(rolling(exposure_ns));
    let cases = [
        ("global shutter, 30 ms claimed, 8°/s", Sweep::new(8.0, 30.0), global, claimed),
        ("global shutter, 30 ms claimed, 30°/s", Sweep::new(30.0, 100.0), global, claimed),
        ("readout reversed, 30°/s", Sweep::new(30.0, 100.0), reversed, claimed),
        ("rolling shutter, 0 claimed, 30°/s", Sweep::new(30.0, 100.0), rolling(exposure_ns), FrameMeta { skew_ns: Some(0), ..claimed }),
        ("still camera, 30 ms claimed", Sweep::new(0.0, 0.0), rolling(exposure_ns), claimed),
        ("slow sweep, 2°/s", Sweep::new(2.0, 10.0), rolling(exposure_ns), claimed),
    ];
    for (name, sw, sh, meta) in cases {
        let frames = render(&sw, sh, 60);
        let runs: Vec<Measured> = [VARIANTS[1], VARIANTS[2], VARIANTS[3]].iter().map(|&v| scan(&frames, &sw, sh, meta, v, loose.clone())).collect();
        for (v, m) in [VARIANTS[1], VARIANTS[2], VARIANTS[3]].iter().zip(&runs) {
            eprintln!(
                "{name:<38} {:<32}: posed {:>2}, camera {:.2} mm, top {:>5} pts rms {:.3} mm worst {:.2} mm, off the top {:.1} %",
                v.name, m.posed, m.cam_rms, m.points, m.top_rms, m.top_worst, 100.0 * m.off_top
            );
        }
        let off = &runs[0];
        assert!(off.posed >= 55 && off.points > 500, "{name}: {} posed, {} points", off.posed, off.points);
        for (c, how) in [(&runs[1], "gyro"), (&runs[2], "pose track")] {
            assert_eq!(c.posed, off.posed, "{name}, {how}");
            assert!(c.top_rms <= 1.05 * off.top_rms + 0.005, "{name}, {how}: top {:.3} mm corrected, {:.3} mm not", c.top_rms, off.top_rms);
            assert!(c.top_worst <= 1.1 * off.top_worst + 0.02, "{name}, {how}: worst {:.2} mm corrected, {:.2} mm not", c.top_worst, off.top_worst);
            assert!(c.cam_rms <= 1.05 * off.cam_rms + 0.05, "{name}, {how}: camera {:.2} mm corrected, {:.2} mm not", c.cam_rms, off.cam_rms);
            assert!(c.off_top <= off.off_top + 0.01, "{name}, {how}: {:.3} off the top corrected, {:.3} not", c.off_top, off.off_top);
        }
    }
}

/// A sweep at 8°/s with the frames' metadata given as a phone may give it:
/// every frame, every other one, all but the first few (whose capture
/// results came late), and with a gyroscope calibration of either kind
/// loaded. The calibration is kept on every frame and never saved anew,
/// and the scan is the one every frame's metadata gives.
#[test]
fn the_gyroscope_calibration_is_kept_however_the_metadata_comes() {
    let sw = Sweep::new(8.0, 30.0);
    let sh = rolling(5_000_000);
    let frames = render(&sw, sh, 40);
    let gate = serde_json::json!({"max_rot_disagree_deg": 10.0});
    let run = |name: &'static str, meta: Given, gyro: Gyro| {
        let m = scan(&frames, &sw, sh, reported(sh), Variant { name, meta, correct: true, gyro }, gate.clone());
        eprintln!(
            "{name:<40}: gyro calibrated on {} of {} frames, saved {}, file changed {}; accepted {}, top {} pts rms {:.3} mm, camera {:.2} mm",
            m.gyro_calibrated, frames.len(), m.gyro_saved, m.gyro_file_changed, m.accepted, m.points, m.top_rms, m.cam_rms
        );
        m
    };
    let every = run("every frame, both offsets", Given::Always, Gyro::Both);
    let others = [
        run("every other frame, both offsets", Given::EveryOther, Gyro::Both),
        run("all but the first 4, both offsets", Given::After(4), Gyro::Both),
        run("every frame, sensor offset alone", Given::Always, Gyro::SensorOnly),
        run("every other frame, sensor offset alone", Given::EveryOther, Gyro::SensorOnly),
    ];
    for m in std::iter::once(&every).chain(&others) {
        assert_eq!((m.gyro_calibrated, m.gyro_saved, m.gyro_file_changed), (frames.len(), 0, false), "{m:?}");
    }
    // a frame without metadata takes the last frame's: the same scan as with every frame's
    assert_eq!((others[0].points, others[0].accepted), (every.points, every.accepted));
    assert!((others[0].top_rms - every.top_rms).abs() < 1e-9);
    // the first few without: those frames are uncorrected, the rest as with every frame's
    assert!(others[1].top_rms < 1.2 * every.top_rms + 0.01, "{:.3} mm against {:.3}", others[1].top_rms, every.top_rms);
}

/// A strobe's frames: where the laser is said to be off no stripe is looked
/// for, whatever is in the picture, and the board's pose is found all the
/// same; a flash is its own frame's, and a frame given nothing after it goes
/// by the shutter's readout again, not by that flash.
#[test]
fn a_strobe_tells_the_engine_where_the_laser_is_and_what_a_flash_lit() {
    let sw = Sweep::new(0.0, 0.0);
    let sh = Shutter { skew_ns: 0, ..rolling(5_000_000) };
    let frames = render(&sw, sh, 6);
    let (mut e, _) = engine("strobe", serde_json::json!({}), true, Gyro::Off, true, 0.0);
    let meta = reported(rolling(28_000_000));
    let flash = FrameMeta { flash_at_ns: Some(24_000_000), flash_ns: Some(2_000_000), ..meta };
    let given = [
        (FrameMeta { laser: Some(true), ..flash }, true),
        (FrameMeta { laser: Some(false), ..flash }, false),
        (flash, true),
        // the laser alone said: the shutter of the frames before, and no flash
        (FrameMeta { laser: Some(false), ..FrameMeta::default() }, false),
        (FrameMeta::default(), true),
        (meta, true),
    ];
    for ((ts, yuv), (m, stripe)) in frames.iter().zip(given) {
        let out = e.process_with(&yuv.frame(), *ts, &m, "film").unwrap().to_vec();
        assert_eq!(out[h::DETECTED], 1.0);
        assert_eq!(out[h::LASER_POINTS] > 0.0, stripe, "{m:?}");
    }
    assert_eq!(e.last_meta(), meta, "what a strobe did in a frame is not the next one's");
}
