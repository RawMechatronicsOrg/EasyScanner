//! The phone's gyroscope as a second witness of the camera's rotation
//! (Android `SensorManager`; deliberately not ARCore, whose video tracking is
//! not wanted here — only the inertial part).
//!
//! A planar board pose separates tilt from shift poorly: near-frontal views
//! tie the two IPPE branches, few corners or blur make the rotation jitter,
//! and that jitter spoils a scan. The rotation between two frames is what a
//! MEMS gyroscope measures well (white noise ≈ 0.01 °/√s, a residual bias of
//! tenths of a degree per second after the OS's own calibration), so once it
//! is tied to the camera it can
//!
//! - check every board rotation against its own ([`Inertial::disagreement_deg`]),
//! - choose the IPPE branch when the board cannot ([`choose_branch`]), across
//!   board dropouts of a few seconds,
//! - with the accelerometer, hold the pose's tilt against gravity
//!   ([`crate::gravity`], [`Inertial::tilt_error_deg`]), and
//! - steady the rotation used to triangulate ([`Smoother`], off by default).
//!
//! Position is never taken from the IMU: the accelerometer integrated twice
//! drifts by centimetres within a fraction of a second. Its samples are also
//! recorded ([`crate::imu_record`]), for the reconstruction to use offline.
//!
//! Conventions:
//! - pose rotations are board→camera ([`Pose`]); the camera's turn from
//!   frame 0 to frame 1 is `R_c0c1 = R0·R1ᵀ` (camera-1 vectors to camera-0);
//! - the gyro measures ω (rad/s) in the IMU frame (Android's sensor frame);
//!   integrated from t0 to t1 it gives `R_i0i1 = Π exp([ω]× dt)`;
//! - `R_ci` takes IMU vectors to camera vectors. Rigidly mounted,
//!   `R_c0c1 = R_ci·R_i0i1·R_ciᵀ`: both turns have the same angle, their axes
//!   differ by `R_ci` (rotation vectors: `r_c = R_ci·r_i`) — the hand-eye
//!   problem, rotation only;
//! - clocks: `t_imu = t_cam + base + offset`. `base` relates the two clocks
//!   (0 when the camera's timestamps are REALTIME, which is the sensors' own
//!   CLOCK_BOOTTIME); `offset` is the small remainder the calibration finds
//!   (sensor pipelines add their delay);
//! - a frame's time `t_cam` is of one kind for a whole session
//!   ([`FrameTime`], [`Inertial::frame_time`]): the sensor timestamp, which
//!   marks the start of the first row's exposure, or — once the frames'
//!   exposure is known — the middle of the exposure of the rows the board
//!   lies on ([`crate::rolling`]), the moment the board's pose belongs to.
//!   With the sensor timestamp the offset also holds the half exposure and
//!   the readout down to the board, which change from frame to frame; with
//!   the board's own time it is left with the pipeline's delay alone. A
//!   calibration keeps the offset on sensor timestamps (`offset_ms`, what
//!   every version reads) and, when the frames' exposure was known as it
//!   was solved, the one on mid-exposure times (`mid_exposure_offset_ms`):
//!   either translates into the other by the mean time from a frame's
//!   timestamp to its board's mid-exposure over the frames it was solved on.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::geom::{
    M3, Pose, V3, add, dot, mat_from_quat, mat_mul, mat_t_vec, mat_vec, norm, quat_from_mat, rotation_distance, scale,
    slerp, sub, sym3_eigen, transpose,
};
use crate::gravity::{AccelBuffer, BoardDown, angle_deg};
use crate::imu_record::{self, ImuRecorder};

/// Sample kinds of `nativeImu`, and of the `imu.bin` records.
pub const KIND_GYRO: i32 = 1;
pub const KIND_ACCEL: i32 = 2;

/// `camera.timestamp_source` when the camera stamps frames with
/// `elapsedRealtimeNanos`, the clock of the sensor events.
pub const SOURCE_REALTIME: &str = "realtime";

pub const IMU_CALIB_FILE: &str = "imu_calib.json";

/// What the frame times given to [`Inertial`] mark.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrameTime {
    /// The sensor timestamp: the start of the first row's exposure.
    #[default]
    Sensor,
    /// The middle of the exposure of the rows the board lies on.
    MidExposure,
}

// ── configuration ───────────────────────────────────────────────────────────

/// The `imu` section of the configuration.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct ImuCfg {
    /// Use the gyroscope: calibration, the rotation check, the guided IPPE
    /// branch choice. Off, the samples are still recorded.
    pub enabled: bool,
    /// Fuse the gyro into the rotation of the pose that triangulates the
    /// laser points. Off by default: not validated on a device yet (README → IMU).
    pub smooth: bool,
    /// How fast the board pulls the fused rotation back (s): longer is
    /// steadier, but calibration errors then leak in for longer.
    pub smooth_tau_s: f64,
    /// A posed frame whose rotation is further than this from the gyro's
    /// prediction is not trusted (degrees, plus a drift allowance per second
    /// of bridged gap). IPPE flips are tens of degrees; jitter is tenths.
    pub disagree_deg: f64,
    /// Write `imu.bin` into photo sessions.
    pub record: bool,
    /// CLOCK_BOOTTIME − CLOCK_MONOTONIC (ns) when the app configured the
    /// core: the second guess for a camera whose timestamp source is not REALTIME.
    pub boot_minus_mono_ns: Option<i64>,
    /// The rate the app asks of the sensors (Hz), for the recording's header.
    pub requested_hz: u32,
    /// The sensors' descriptions, one object per kind, copied into the
    /// recording's header.
    pub sensors: Value,
    /// Calibration readiness: this many consistent frame pairs …
    pub min_pairs: usize,
    /// … turning at least this much (rms, degrees) about the second-best
    /// excited axis — rotation about one axis alone leaves `R_ci` free about it …
    pub min_spread_deg: f64,
    /// … and fitting the gyro within this (rms angle per pair, degrees).
    pub max_rms_deg: f64,
    /// Time offsets searched, ± (ms).
    pub max_offset_ms: f64,
    /// Calibration frames: a pose on at least this many corners (2/3 of the
    /// board's own where that is fewer: the A4 board has 15) …
    pub min_corners: usize,
    /// … fitting within this (reprojection rms, px) …
    pub max_reproj_px: f64,
    /// … and an unambiguous IPPE branch (runner-up error / best).
    pub min_margin: f64,
}

impl Default for ImuCfg {
    fn default() -> Self {
        ImuCfg {
            enabled: true,
            smooth: false,
            smooth_tau_s: 0.15,
            disagree_deg: 2.5,
            record: true,
            boot_minus_mono_ns: None,
            requested_hz: 200,
            sensors: Value::Null,
            min_pairs: 60,
            min_spread_deg: 3.0,
            max_rms_deg: 0.8,
            max_offset_ms: 100.0,
            min_corners: 20,
            max_reproj_px: 1.0,
            min_margin: 4.0,
        }
    }
}

// ── quaternions ─────────────────────────────────────────────────────────────

/// Unit quaternion `[w, x, y, z]` (Hamilton), the same convention as
/// [`quat_from_mat`] / [`mat_from_quat`]: `q_mul(a, b)` is `R(a)·R(b)`.
pub type Quat = [f64; 4];
pub const Q_IDENTITY: Quat = [1.0, 0.0, 0.0, 0.0];

pub fn q_mul(a: Quat, b: Quat) -> Quat {
    let [aw, ax, ay, az] = a;
    let [bw, bx, by, bz] = b;
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

pub fn q_conj(q: Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

pub fn q_normalize(q: Quat) -> Quat {
    let n = q.iter().map(|c| c * c).sum::<f64>().sqrt();
    q.map(|c| c / n)
}

/// The turn by `|v|` radians about `v`.
pub fn q_exp(v: V3) -> Quat {
    let th = norm(v);
    if th < 1e-12 {
        return q_normalize([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]);
    }
    let (s, c) = (0.5 * th).sin_cos();
    let k = s / th;
    [c, v[0] * k, v[1] * k, v[2] * k]
}

/// Rotation vector (axis × angle, angle in [0, π]) of a unit quaternion.
pub fn q_log(q: Quat) -> V3 {
    let q = if q[0] < 0.0 { q.map(|c| -c) } else { q };
    let v = [q[1], q[2], q[3]];
    let vn = norm(v);
    if vn < 1e-12 {
        return scale(v, 2.0);
    }
    scale(v, 2.0 * vn.atan2(q[0]) / vn)
}

fn lerp3(a: V3, b: V3, f: f64) -> V3 {
    add(a, scale(sub(b, a), f))
}

fn norm2(a: V3) -> f64 {
    dot(a, a)
}

// ── gyro samples and their integration ──────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GyroSample {
    /// Sensor timestamp, ns (CLOCK_BOOTTIME).
    pub t_ns: i64,
    /// Angular velocity in the IMU frame, rad/s.
    pub w: V3,
}

/// Samples may fall short of an interval's ends by this much (ω held): the
/// newest frame is often processed before the gyro samples of its very end.
pub const EXTRAPOLATE_NS: f64 = 30e6;
/// A gap between samples longer than this (a stalled sensor) breaks coverage.
pub const MAX_GAP_NS: i64 = 60_000_000;

/// The sample interval holding `t`: the last sample at or before it, clamped
/// to the ends.
fn seg(s: &[GyroSample], t: f64) -> usize {
    s.partition_point(|x| x.t_ns as f64 <= t).saturating_sub(1).min(s.len() - 1)
}

/// The IMU's turn from sample `k` to time `t`, bias removed: ω linear between
/// samples (evaluated at the sub-interval's midpoint, so a whole interval is
/// the trapezoid of its two ends), held constant past either end.
fn partial(s: &[GyroSample], k: usize, t: f64, bias: V3) -> Quat {
    let a = &s[k];
    let ta = a.t_ns as f64;
    let w = match s.get(k + 1) {
        Some(b) if t > ta => lerp3(a.w, b.w, 0.5 * (t - ta) / (b.t_ns - a.t_ns) as f64),
        _ => a.w,
    };
    q_exp(scale(sub(w, bias), (t - ta) * 1e-9))
}

/// `s` reaches from `t0` to `t1` (within [`EXTRAPOLATE_NS`]) without a gap
/// longer than [`MAX_GAP_NS`] in between.
pub fn covers(s: &[GyroSample], t0: f64, t1: f64) -> bool {
    let (Some(first), Some(last)) = (s.first(), s.last()) else { return false };
    if first.t_ns as f64 > t0 + EXTRAPOLATE_NS || (last.t_ns as f64) < t1 - EXTRAPOLATE_NS {
        return false;
    }
    let (i0, i1) = (seg(s, t0), (seg(s, t1) + 1).min(s.len() - 1));
    s[i0..=i1].windows(2).all(|p| p[1].t_ns - p[0].t_ns <= MAX_GAP_NS)
}

/// The IMU's turn `R_i0i1` from `t0` to `t1` (ns, the samples' clock; either
/// order), with `bias` (rad/s) taken off every sample. `None` when the
/// samples do not cover the interval.
pub fn integrate(s: &[GyroSample], t0: f64, t1: f64, bias: V3) -> Option<Quat> {
    if t1 < t0 {
        return integrate(s, t1, t0, bias).map(q_conj);
    }
    if !covers(s, t0, t1) {
        return None;
    }
    let (k0, k1) = (seg(s, t0), seg(s, t1));
    let mut q = q_conj(partial(s, k0, t0, bias));
    for k in k0..k1 {
        q = q_mul(q, partial(s, k, s[k + 1].t_ns as f64, bias));
    }
    Some(q_normalize(q_mul(q, partial(s, k1, t1, bias))))
}

/// Prefix-integrated samples: the turn between any two times inside costs
/// two lookups instead of a walk — what lets the calibration try hundreds of
/// time offsets. The same discretisation as [`integrate`].
struct Preint<'a> {
    s: &'a [GyroSample],
    bias: V3,
    /// Orientation at each sample relative to the first.
    q: Vec<Quat>,
}

impl<'a> Preint<'a> {
    fn new(s: &'a [GyroSample], bias: V3) -> Self {
        let mut q = Vec::with_capacity(s.len());
        q.push(Q_IDENTITY);
        for k in 0..s.len().saturating_sub(1) {
            q.push(q_mul(q[k], partial(s, k, s[k + 1].t_ns as f64, bias)));
        }
        Preint { s, bias, q }
    }

    fn at(&self, t: f64) -> Quat {
        let k = seg(self.s, t);
        q_mul(self.q[k], partial(self.s, k, t, self.bias))
    }

    fn between(&self, t0: f64, t1: f64) -> Quat {
        q_normalize(q_mul(q_conj(self.at(t0)), self.at(t1)))
    }
}

/// The last few seconds of gyro samples, oldest first.
pub struct GyroBuffer {
    s: Vec<GyroSample>,
    span_ns: i64,
}

impl GyroBuffer {
    pub fn new(span_ns: i64) -> Self {
        GyroBuffer { s: Vec::new(), span_ns }
    }

    pub fn push(&mut self, t_ns: i64, w: V3) {
        if self.s.last().is_some_and(|l| t_ns <= l.t_ns) || !w.iter().all(|c| c.is_finite()) {
            // a repeat (the sensor clock never runs backwards) or garbage
            return;
        }
        self.s.push(GyroSample { t_ns, w });
        let keep = t_ns - self.span_ns;
        if self.s[0].t_ns < keep - 1_000_000_000 {
            // in chunks, not on every sample
            let i = self.s.partition_point(|x| x.t_ns < keep);
            self.s.drain(..i);
        }
    }

    pub fn samples(&self) -> &[GyroSample] {
        &self.s
    }

    pub fn newest(&self) -> Option<i64> {
        self.s.last().map(|s| s.t_ns)
    }

    /// Delivered rate over the newest second of samples (Hz).
    pub fn rate_hz(&self) -> f64 {
        let Some(last) = self.s.last() else { return 0.0 };
        let i = self.s.partition_point(|x| x.t_ns < last.t_ns - 1_000_000_000);
        let n = self.s.len() - i;
        if n < 2 { 0.0 } else { (n - 1) as f64 / ((last.t_ns - self.s[i].t_ns) as f64 * 1e-9) }
    }

    pub fn integrate(&self, t0: f64, t1: f64, bias: V3) -> Option<Quat> {
        integrate(&self.s, t0, t1, bias)
    }

    /// A copy of the samples spanning [lo, hi], one more on either side.
    pub fn window(&self, lo: f64, hi: f64) -> Vec<GyroSample> {
        if self.s.is_empty() {
            return Vec::new();
        }
        let i0 = seg(&self.s, lo);
        let i1 = self.s.partition_point(|x| x.t_ns as f64 <= hi).min(self.s.len() - 1);
        self.s[i0..=i1].to_vec()
    }
}

// ── the hand-eye rotation (Horn's closed form) ──────────────────────────────

/// The rotation `R` minimising `Σ wₖ‖bₖ − R·aₖ‖²` (Horn 1987): the unit
/// quaternion is the eigenvector of the largest eigenvalue of a symmetric
/// 4×4 built from the cross-covariance. Unlike an SVD of the 3×3 it needs no
/// special case when the vectors span only a plane. `None` for no signal.
pub fn horn(pairs: impl Iterator<Item = (V3, V3, f64)>) -> Option<M3> {
    let mut s = [[0.0; 3]; 3];
    for (a, b, w) in pairs {
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += w * a[i] * b[j];
            }
        }
    }
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
    let n = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    sym4_top_eigvec(&n).map(mat_from_quat)
}

/// Unit eigenvector of the largest eigenvalue of a symmetric 4×4 (cyclic
/// Jacobi, as `geom::sym3_eigen`).
fn sym4_top_eigvec(m: &[[f64; 4]; 4]) -> Option<Quat> {
    let mut a = *m;
    let mut v = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let size: f64 = a.iter().flatten().map(|x| x.abs()).sum();
    if size.is_nan() || size <= 1e-300 {
        return None;
    }
    for _ in 0..64 {
        let off: f64 = (0..4).flat_map(|p| (p + 1..4).map(move |q| (p, q))).map(|(p, q)| a[p][q].abs()).sum();
        if off < 1e-15 * size {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let (kp, kq) = (row[p], row[q]);
                    row[p] = c * kp - s * kq;
                    row[q] = s * kp + c * kq;
                }
                let (rp, rq) = (a[p], a[q]);
                a[p] = std::array::from_fn(|k| c * rp[k] - s * rq[k]);
                a[q] = std::array::from_fn(|k| s * rp[k] + c * rq[k]);
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    let i = (0..4).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j]))?;
    Some(q_normalize([v[0][i], v[1][i], v[2][i], v[3][i]]))
}

/// How far `r` is from the nearest axis-aligned rotation (a signed
/// permutation), degrees. A phone camera is mounted square to the body, so a
/// real `R_ci` is within a few degrees of one; 90 when no permutation fits.
pub fn axis_alignment_deg(r: &M3) -> f64 {
    let mut p = [[0.0; 3]; 3];
    let mut used = [false; 3];
    for i in 0..3 {
        let j = (0..3).max_by(|&a, &b| r[i][a].abs().total_cmp(&r[i][b].abs())).unwrap();
        if used[j] {
            return 90.0;
        }
        used[j] = true;
        p[i][j] = r[i][j].signum();
    }
    let det = dot(p[0], crate::geom::cross(p[1], p[2]));
    if det < 0.0 { 90.0 } else { rotation_distance(&p, r).to_degrees() }
}

/// RMS turn (degrees) along the three principal axes of a set of rotation
/// vectors, largest first: the excitation the calibration had.
pub fn spread_deg(vs: impl Iterator<Item = V3>) -> [f64; 3] {
    let mut m = [[0.0; 3]; 3];
    let mut n = 0usize;
    for v in vs {
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += v[i] * v[j];
            }
        }
        n += 1;
    }
    if n == 0 {
        return [0.0; 3];
    }
    let (vals, _) = sym3_eigen(&m.map(|row| row.map(|x| x / n as f64)));
    vals.map(|l| l.max(0.0).sqrt().to_degrees())
}

// ── the calibration: camera↔IMU rotation, time offset, gyro bias ────────────

/// Two good board frames and the gyro samples around them.
#[derive(Clone, Debug)]
pub struct CalibPair {
    /// Camera timestamps of the two frames.
    pub t0_ns: i64,
    pub t1_ns: i64,
    /// The camera's turn between them from the board, `R0·R1ᵀ`.
    pub r_c: M3,
    /// Gyro samples (IMU clock) spanning both frames ± the offsets searched.
    pub samples: Vec<GyroSample>,
}

#[derive(Clone, Copy, Debug)]
pub struct Solution {
    pub r_ci: M3,
    /// `t_imu = t_cam + base + offset_ns`
    pub offset_ns: f64,
    pub bias: V3,
    /// RMS angle between the board's and the gyro's turn over the inliers.
    pub rms_deg: f64,
    pub inliers: usize,
    pub spread_deg: [f64; 3],
    /// The best offset sits at the end of the searched range: the true one
    /// may lie outside it.
    pub at_edge: bool,
}

/// Solve `R_ci`, the time offset and the gyro bias from frame pairs.
///
/// For a candidate offset the gyro's turn of every pair is integrated over
/// the pair's shifted interval and `R_ci` follows in closed form ([`horn`]
/// on the rotation vectors); the offset is the one whose closed-form fit
/// leaves the least residual — a 5 ms grid over ±`half_range_ns`, then
/// 0.25 ms around the best. The bias is then solved linearly from the
/// residuals (a bias `b` adds `b·Δt` to a pair's rotation vector, to first
/// order) and the gyro re-integrated with it, offset refined again, four
/// rounds; pairs off by more than 4× the median (≥ 1°) are dropped from the
/// second round on (a flipped or motion-blurred pose slipped through).
///
/// Joint, rather than taking the bias from moments of stillness: a hand-held
/// phone is never still, and every pair constrains the bias as it turns.
pub fn solve(pairs: &[CalibPair], base_ns: i64, half_range_ns: f64, bias0: V3) -> Option<Solution> {
    if pairs.len() < 3 {
        return None;
    }
    let base = base_ns as f64;
    let rc: Vec<V3> = pairs.iter().map(|p| q_log(quat_from_mat(&p.r_c))).collect();
    let dt: Vec<f64> = pairs.iter().map(|p| (p.t1_ns - p.t0_ns) as f64 * 1e-9).collect();
    let ri_at = |pre: &[Preint], off: f64| -> Vec<V3> {
        pairs
            .iter()
            .zip(pre)
            .map(|(p, q)| q_log(q.between(p.t0_ns as f64 + base + off, p.t1_ns as f64 + base + off)))
            .collect()
    };
    let fit = |ri: &[V3], mask: &[bool]| -> Option<(M3, f64)> {
        let sel = || ri.iter().zip(&rc).zip(mask).filter(|(_, m)| **m).map(|((a, b), _)| (*a, *b));
        let r = horn(sel().map(|(a, b)| (a, b, 1.0)))?;
        let (ss, n) = sel().fold((0.0, 0usize), |(ss, n), (a, b)| (ss + norm2(sub(b, mat_vec(&r, a))), n + 1));
        Some((r, ss / n.max(1) as f64))
    };
    let search = |pre: &[Preint], lo: f64, hi: f64, step: f64, mask: &[bool]| -> Option<f64> {
        let n = ((hi - lo) / step).round().max(0.0) as usize;
        let mut best: Option<(f64, f64)> = None;
        for i in 0..=n {
            let off = lo + i as f64 * step;
            if let Some((_, c)) = fit(&ri_at(pre, off), mask)
                && best.is_none_or(|b| c < b.1)
            {
                best = Some((off, c));
            }
        }
        best.map(|b| b.0)
    };

    let mut mask = vec![true; pairs.len()];
    let mut bias = bias0;
    let mut pre: Vec<Preint> = pairs.iter().map(|p| Preint::new(&p.samples, bias)).collect();
    let coarse = 5e6f64.min(half_range_ns.max(1e6) / 4.0);
    let mut off = search(&pre, -half_range_ns, half_range_ns, coarse, &mask)?;
    let at_edge = off.abs() >= half_range_ns - 0.5 * coarse;
    off = search(&pre, off - coarse, off + coarse, 0.25e6, &mask)?;
    for round in 0..4 {
        let ri = ri_at(&pre, off);
        let (r, _) = fit(&ri, &mask)?;
        if round > 0 {
            let err: Vec<f64> = ri.iter().zip(&rc).map(|(a, b)| norm(sub(*b, mat_vec(&r, *a)))).collect();
            let lim = (4.0 * median(err.clone())).max(1f64.to_radians());
            mask = err.iter().map(|&e| e <= lim).collect();
        }
        // r_i(b + Δb) ≈ r_i(b) − Δb·Δt  →  Δb = Σ Δt·(r_i − Rᵀr_c) / Σ Δt²
        let (mut num, mut den) = ([0.0; 3], 0.0);
        for k in (0..pairs.len()).filter(|&k| mask[k]) {
            num = add(num, scale(sub(ri[k], mat_t_vec(&r, rc[k])), dt[k]));
            den += dt[k] * dt[k];
        }
        if den > 0.0 {
            bias = add(bias, scale(num, 1.0 / den));
        }
        pre = pairs.iter().map(|p| Preint::new(&p.samples, bias)).collect();
        off = search(&pre, off - 3e6, off + 3e6, 0.25e6, &mask)?;
    }
    let ri = ri_at(&pre, off);
    let (r_ci, _) = fit(&ri, &mask)?;
    let angles: Vec<f64> = (0..pairs.len())
        .filter(|&k| mask[k])
        .map(|k| rotation_distance(&pairs[k].r_c, &conjugate(&r_ci, &mat_from_quat(q_exp(ri[k])))))
        .collect();
    let inliers = angles.len();
    let rms = (angles.iter().map(|a| a * a).sum::<f64>() / inliers.max(1) as f64).sqrt();
    Some(Solution {
        r_ci,
        offset_ns: off,
        bias,
        rms_deg: rms.to_degrees(),
        inliers,
        spread_deg: spread_deg((0..pairs.len()).filter(|&k| mask[k]).map(|k| rc[k])),
        at_edge,
    })
}

/// The board-vs-gyro fit of pairs under a calibration in use: the median
/// angle (degrees), and the bias correction the agreeing pairs suggest.
pub fn evaluate(pairs: &[CalibPair], base_ns: i64, a: &Active) -> Option<(f64, V3)> {
    let base = base_ns as f64;
    let mut res = Vec::with_capacity(pairs.len());
    for p in pairs {
        let q = integrate(&p.samples, p.t0_ns as f64 + base + a.offset_ns, p.t1_ns as f64 + base + a.offset_ns, a.bias)?;
        let ri = q_log(q);
        // the board's turn in the IMU frame
        let rb = mat_t_vec(&a.r_ci, q_log(quat_from_mat(&p.r_c)));
        res.push((sub(ri, rb), (p.t1_ns - p.t0_ns) as f64 * 1e-9));
    }
    if res.is_empty() {
        return None;
    }
    let med = median(res.iter().map(|(e, _)| norm(*e)).collect());
    let lim = (4.0 * med).max(1f64.to_radians());
    let (mut num, mut den) = ([0.0; 3], 0.0);
    for (e, dt) in res.iter().filter(|(e, _)| norm(*e) <= lim) {
        num = add(num, scale(*e, *dt));
        den += dt * dt;
    }
    Some((med.to_degrees(), if den > 0.0 { scale(num, 1.0 / den) } else { [0.0; 3] }))
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `R·M·Rᵀ`: an IMU-frame turn seen in the camera frame.
fn conjugate(r_ci: &M3, m: &M3) -> M3 {
    mat_mul(&mat_mul(r_ci, m), &transpose(r_ci))
}

/// Frame pairs for the calibration, collected from good board frames only.
#[derive(Default)]
pub struct Calibrator {
    good: VecDeque<(i64, M3)>,
    /// Pairs waiting for the gyro to cover their window.
    pending: VecDeque<(i64, M3, i64, M3)>,
    pairs: Vec<CalibPair>,
    last_pair_ns: Option<i64>,
}

impl Calibrator {
    /// A pair's first frame is the newest good one at least this far back:
    /// long enough to turn several degrees, short enough for the bias to
    /// stay small against the board's noise …
    const PAIR_GAP_NS: i64 = 250_000_000;
    /// … and never older than this.
    const PAIR_MAX_NS: i64 = 1_000_000_000;
    /// At most one new pair this often: neighbouring pairs share frames and
    /// their noise.
    const PAIR_EVERY_NS: i64 = 100_000_000;
    /// The newest pairs kept (~24 s of turning): a solve runs on the
    /// processing thread, ~7 ms on a desktop core for 210 pairs, so a few
    /// frames' worth on a phone at this cap — every 15 new pairs, and only
    /// until a calibration is accepted.
    const MAX_PAIRS: usize = 240;
    /// Pending pairs the gyro never covered are dropped after this.
    const PENDING_NS: i64 = 3_000_000_000;

    pub fn clear(&mut self) {
        *self = Calibrator::default();
    }

    pub fn pairs(&self) -> &[CalibPair] {
        &self.pairs
    }

    /// A good board frame (camera clock, board→camera rotation).
    pub fn add_frame(&mut self, ts: i64, r: M3) {
        if self.good.back().is_some_and(|&(t, _)| ts <= t) {
            // a reopened camera restarted its clock
            self.good.clear();
            self.pending.clear();
            self.last_pair_ns = None;
        }
        while self.good.front().is_some_and(|&(t, _)| t < ts - Self::PAIR_MAX_NS) {
            self.good.pop_front();
        }
        while self.pending.front().is_some_and(|p| p.2 < ts - Self::PENDING_NS) {
            self.pending.pop_front();
        }
        if self.last_pair_ns.is_none_or(|t| ts - t >= Self::PAIR_EVERY_NS)
            && let Some(&(t0, r0)) = self.good.iter().rev().find(|(t, _)| ts - t >= Self::PAIR_GAP_NS)
        {
            self.pending.push_back((t0, r0, ts, r));
            self.last_pair_ns = Some(ts);
        }
        self.good.push_back((ts, r));
    }

    /// Complete the pending pairs the gyro now covers (`window_ns`: the
    /// offsets searched, ±). Returns how many were added.
    pub fn collect(&mut self, gyro: &GyroBuffer, base_ns: i64, window_ns: f64) -> usize {
        let Some(newest) = gyro.newest() else { return 0 };
        let mut added = 0;
        while let Some(&(t0, r0, t1, r1)) = self.pending.front() {
            let lo = t0 as f64 + base_ns as f64 - window_ns - 10e6;
            let hi = t1 as f64 + base_ns as f64 + window_ns + 10e6;
            if hi > newest as f64 {
                break;
            }
            self.pending.pop_front();
            let samples = gyro.window(lo, hi);
            if covers(&samples, lo, hi) {
                self.pairs.push(CalibPair { t0_ns: t0, t1_ns: t1, r_c: mat_mul(&r0, &transpose(&r1)), samples });
                added += 1;
            }
        }
        if self.pairs.len() > Self::MAX_PAIRS {
            self.pairs.drain(..self.pairs.len() - Self::MAX_PAIRS);
        }
        added
    }
}

// ── the calibration file ────────────────────────────────────────────────────

/// One camera's entry in `imu_calib.json`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ImuCalib {
    /// `R_ci`, camera ← IMU (`v_cam = R_ci·v_imu`), as a unit quaternion w, x, y, z.
    pub q_ci_wxyz: [f64; 4],
    /// `t_imu = t_cam + base + offset` (ms); `base` is 0 for a REALTIME camera.
    pub offset_ms: f64,
    /// The gyro bias left after the OS's calibration when it was solved
    /// (rad/s); it drifts, and is tracked from the board while in use.
    pub gyro_bias_rad_s: V3,
    pub rms_deg: f64,
    pub pairs: usize,
    pub spread_deg: [f64; 3],
    /// The camera's timestamp source it was solved with: the offset holds only for it.
    pub timestamp_source: String,
    #[serde(default)]
    pub saved_unix_s: Option<f64>,
    /// `t_imu = t_cam + base + offset` (ms) for frame times at the middle of
    /// the board's exposure ([`FrameTime::MidExposure`]): the pipeline's
    /// delay alone. Known when the frames' exposure was known while it was
    /// solved; `offset_ms` is then its translation to sensor timestamps.
    /// Absent otherwise, and then not written: such a file is as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mid_exposure_offset_ms: Option<f64>,
}

#[derive(Serialize, Deserialize, Default)]
struct ImuCalibFile {
    /// Keyed by camera id: each back camera is mounted on its own.
    cameras: BTreeMap<String, ImuCalib>,
}

impl ImuCalib {
    pub fn r_ci(&self) -> M3 {
        mat_from_quat(q_normalize(self.q_ci_wxyz))
    }

    /// Mounted square to the body, a sane offset and bias, a fit that held.
    pub fn plausible(&self) -> bool {
        let qn = self.q_ci_wxyz.iter().map(|c| c * c).sum::<f64>().sqrt();
        (qn - 1.0).abs() < 1e-3
            && axis_alignment_deg(&self.r_ci()) <= 10.0
            && self.offset_ms.abs() <= 250.0
            && self.mid_exposure_offset_ms.is_none_or(|o| o.abs() <= 250.0)
            && norm(self.gyro_bias_rad_s) <= 0.05
            && self.rms_deg.is_finite()
            && self.rms_deg <= 2.0
    }
}

fn read_calib_file(dir: &Path) -> Option<ImuCalibFile> {
    let mut v: Value = serde_json::from_str(&fs::read_to_string(dir.join(IMU_CALIB_FILE)).ok()?).ok()?;
    if let Some(cameras) = v.get_mut("cameras").and_then(Value::as_object_mut) {
        // development builds of the mid-exposure times put that offset in `offset_ms` and said so in
        // `frame_time`: an entry without the offset on sensor timestamps, which nothing can use as such
        cameras.retain(|id, c| {
            let mid_only = c.get("frame_time").and_then(Value::as_str) == Some("mid_exposure");
            if mid_only {
                log::warn!("{IMU_CALIB_FILE}: camera {id} holds a calibration without its offset on sensor timestamps — ignoring");
            }
            !mid_only
        });
    }
    serde_json::from_value(v).ok()
}

/// This camera's saved calibration, when it is plausible and was solved with
/// the camera's current timestamp source.
pub fn load_imu_calib(dir: &Path, camera_id: &str, source: &str) -> Option<ImuCalib> {
    let c = read_calib_file(dir)?.cameras.remove(camera_id)?;
    if c.timestamp_source != source {
        log::warn!("{IMU_CALIB_FILE}: camera {camera_id} was calibrated with timestamps {:?}, not {source:?}", c.timestamp_source);
        return None;
    }
    if !c.plausible() {
        log::warn!("{IMU_CALIB_FILE}: camera {camera_id} holds an implausible calibration — ignoring");
        return None;
    }
    Some(c)
}

/// Save this camera's calibration, keeping the other cameras' (through a
/// temporary file: a reader never finds half of one).
pub fn save_imu_calib(dir: &Path, camera_id: &str, c: &ImuCalib) -> io::Result<()> {
    let mut f = read_calib_file(dir).unwrap_or_default();
    f.cameras.insert(camera_id.to_string(), c.clone());
    let tmp = dir.join(format!("{IMU_CALIB_FILE}.tmp"));
    fs::write(&tmp, serde_json::to_string_pretty(&f)?)?;
    fs::rename(&tmp, dir.join(IMU_CALIB_FILE))
}

// ── uses: the rotation check, the branch choice, smoothing ──────────────────

/// A calibration in use: `R_ci`, the offset, and the bias as tracked.
#[derive(Clone, Copy, Debug)]
pub struct Active {
    pub r_ci: M3,
    pub offset_ns: f64,
    pub bias: V3,
}

/// The camera's turn `R_c0c1` between two camera timestamps, from the gyro.
pub fn cam_turn(gyro: &[GyroSample], a: &Active, base_ns: i64, t0: i64, t1: i64) -> Option<M3> {
    let shift = base_ns as f64 + a.offset_ns;
    let q = integrate(gyro, t0 as f64 + shift, t1 as f64 + shift, a.bias)?;
    Some(conjugate(&a.r_ci, &mat_from_quat(q)))
}

/// The board→camera rotation at `t1` predicted from the one at `t0`.
fn propagate(r0: &M3, turn_c0c1: &M3) -> M3 {
    mat_mul(&transpose(turn_c0c1), r0)
}

/// What the gyro says about one posed frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    /// Angle between the board's rotation and the gyro's prediction from the
    /// last trusted frame (degrees); `None` when there was nothing to compare with.
    pub disagreement_deg: Option<f64>,
    /// This frame's rotation is now the reference (agreed, anchored, or a
    /// consistent run replaced a reference that was itself wrong).
    pub trusted: bool,
    /// The reference was replaced by a run that disagreed with it.
    pub reanchored: bool,
}

/// Every posed frame's rotation against the gyro's prediction from the last
/// trusted one — normally the frame before, so the gyro bridges one frame
/// interval and its errors stay far below an IPPE flip (tens of degrees).
///
/// A frame that disagrees is not a reference for the next, so one flipped
/// frame does not also condemn the correct one after it. A reference that
/// was itself wrong (the board was first seen on the wrong branch) is
/// replaced once [`Self::RUN_FRAMES`] frames in a row disagree with it but
/// agree with each other. New references are preferably unambiguous frames.
#[derive(Default)]
pub struct RotationCheck {
    reference: Option<(i64, M3)>,
    run: Vec<(i64, M3)>,
    unanchored: u32,
}

impl RotationCheck {
    /// Board dropouts the gyro bridges.
    pub const MAX_BRIDGE_NS: i64 = 3_000_000_000;
    pub const RUN_FRAMES: usize = 3;
    /// A new reference wants an IPPE margin of at least this …
    pub const ANCHOR_MARGIN: f64 = 3.0;
    /// … unless no posed frame has had one for this many frames.
    pub const ANCHOR_PATIENCE: u32 = 15;
    /// Allowance for bias and offset errors over a bridged gap (°/s).
    pub const DRIFT_DEG_PER_S: f64 = 0.5;

    pub fn reset(&mut self) {
        *self = RotationCheck::default();
    }

    pub fn reference(&self) -> Option<(i64, M3)> {
        self.reference
    }

    /// The board→camera rotation at `ts` predicted from the reference.
    pub fn predict(&self, ts: i64, rel: impl Fn(i64, i64) -> Option<M3>) -> Option<M3> {
        let (t0, r0) = self.reference?;
        (ts >= t0 && ts - t0 <= Self::MAX_BRIDGE_NS).then_some(())?;
        rel(t0, ts).map(|c| propagate(&r0, &c))
    }

    /// Judge the board rotation `r` of the frame at `ts` (`margin`: its IPPE
    /// margin); `rel` is the camera's turn between two timestamps from the gyro.
    pub fn step(
        &mut self,
        ts: i64,
        r: M3,
        margin: Option<f64>,
        thr_deg: f64,
        rel: impl Fn(i64, i64) -> Option<M3>,
    ) -> Verdict {
        let Some((t0, _)) = self.reference else { return self.anchor(ts, r, margin) };
        let Some(pred) = self.predict(ts, &rel) else {
            // too old, from before a clock restart, or the gyro has a gap
            self.reference = None;
            self.run.clear();
            return self.anchor(ts, r, margin);
        };
        let d = rotation_distance(&pred, &r).to_degrees();
        if d <= thr_deg + Self::DRIFT_DEG_PER_S * (ts - t0) as f64 * 1e-9 {
            self.reference = Some((ts, r));
            self.run.clear();
            return Verdict { disagreement_deg: Some(d), trusted: true, reanchored: false };
        }
        // disagrees: does it continue a run that agrees with itself?
        let along = self
            .run
            .last()
            .and_then(|&(tl, rl)| rel(tl, ts).map(|c| rotation_distance(&propagate(&rl, &c), &r).to_degrees()));
        if along.is_none_or(|a| a > thr_deg) {
            self.run.clear();
        }
        self.run.push((ts, r));
        if self.run.len() >= Self::RUN_FRAMES {
            // the board has said something else, consistently, for several
            // frames: the reference was the odd one out
            self.reference = Some((ts, r));
            self.run.clear();
            return Verdict { disagreement_deg: along, trusted: true, reanchored: true };
        }
        Verdict { disagreement_deg: Some(d), trusted: false, reanchored: false }
    }

    fn anchor(&mut self, ts: i64, r: M3, margin: Option<f64>) -> Verdict {
        if margin.is_some_and(|m| m >= Self::ANCHOR_MARGIN) || self.unanchored >= Self::ANCHOR_PATIENCE {
            self.reference = Some((ts, r));
            self.unanchored = 0;
            return Verdict { disagreement_deg: None, trusted: true, reanchored: false };
        }
        self.unanchored += 1;
        Verdict { disagreement_deg: None, trusted: false, reanchored: false }
    }
}

/// What the sensors know of a frame's rotation before the board is solved.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hints {
    /// The board→camera rotation the gyroscope predicts.
    pub rotation: Option<M3>,
    /// Down in the board's frame, as learned, and in the camera's, as felt.
    pub down: Option<(V3, V3)>,
}

/// Index of the IPPE branch to keep among `cands` (board→camera rotation,
/// reprojection rms), and the margin (runner-up error / best; 99 for one).
///
/// The better-fitting branch wins unless the two tie (margin < 3, a
/// near-frontal view, where the winner would flip frame to frame). Then
/// gravity decides, if it holds one tilt right and the other not; then the
/// branch the gyro predicts (the last trusted rotation turned by the gyro
/// since) is kept when it is clearly the nearer one; without a usable
/// prediction, the one nearest the previous pose (`prev`) — which
/// fails when that pose was already wrong or the board was lost meanwhile,
/// the cases the prediction covers. Either way not a branch that fits more
/// than twice as badly.
pub fn choose_branch(cands: &[(M3, f64)], prev: Option<&M3>, hints: &Hints) -> Option<(usize, f64)> {
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by(|&a, &b| cands[a].1.total_cmp(&cands[b].1));
    let best = *order.first()?;
    let margin = if order.len() > 1 { cands[order[1]].1 / cands[best].1.max(1e-6) } else { 99.0 };
    if cands.len() < 2 || margin >= 3.0 {
        return Some((best, margin));
    }
    let nearest = |to: &M3| {
        let mut d: Vec<(usize, f64)> = (0..cands.len()).map(|i| (i, rotation_distance(to, &cands[i].0))).collect();
        d.sort_by(|a, b| a.1.total_cmp(&b.1));
        d
    };
    let fits = |i: usize| cands[i].1 <= cands[best].1 * 2.0;
    if let Some((board, cam)) = hints.down {
        let tilt = |i: usize| angle_deg(mat_vec(&cands[i].0, board), cam);
        let (a, b) = (order[0], order[1]);
        let (right, other) = if tilt(a) <= tilt(b) { (a, b) } else { (b, a) };
        // the iOS app's 0.045 and 0.02 rad
        if tilt(right) < 2.6 && tilt(other) - tilt(right) > 1.15 && fits(right) {
            return Some((right, margin));
        }
    }
    if let Some(p) = &hints.rotation {
        let d = nearest(p);
        if d[0].1 < 0.5 * d[1].1 && fits(d[0].0) {
            return Some((d[0].0, margin));
        }
    }
    if let Some(p) = prev {
        let n = nearest(p)[0].0;
        if fits(n) {
            return Some((n, margin));
        }
    }
    Some((best, margin))
}

/// Complementary fusion of the board's rotation with the gyro's: the gyro
/// carries the rotation from frame to frame (low noise at high frequency),
/// the board pulls it back with gain `dt / (τ + dt)` (no drift at low
/// frequency). At 30 fps and τ = 0.15 s the board's frame-to-frame jitter
/// drops to about a third. Frames the check does not trust are not followed.
///
/// The tradeoff: errors of the calibration (offset, bias, `R_ci`) now reach
/// the pose, low-passed, and a wrong one lags the board by about τ.
#[derive(Default)]
pub struct Smoother {
    state: Option<(i64, M3)>,
}

impl Smoother {
    /// Larger gaps start again from the board.
    const MAX_GAP_NS: i64 = 500_000_000;

    pub fn reset(&mut self) {
        self.state = None;
    }

    pub fn update(&mut self, ts: i64, r_board: M3, trusted: bool, tau_s: f64, thr_deg: f64, rel: impl Fn(i64, i64) -> Option<M3>) {
        let fused = match self.state {
            Some((t0, r0)) if ts > t0 && ts - t0 <= Self::MAX_GAP_NS => match rel(t0, ts) {
                Some(c) => {
                    let pred = propagate(&r0, &c);
                    let dt = (ts - t0) as f64 * 1e-9;
                    if rotation_distance(&pred, &r_board).to_degrees() > 3.0 * thr_deg && trusted {
                        // the check took a new reference: so does the fusion
                        r_board
                    } else if trusted {
                        slerp(&pred, &r_board, dt / (tau_s.max(1e-3) + dt))
                    } else {
                        pred
                    }
                }
                None => r_board,
            },
            _ => r_board,
        };
        self.state = Some((ts, fused));
    }

    /// The fused rotation of the frame at `ts`, if it was updated with it.
    pub fn at(&self, ts: i64) -> Option<M3> {
        self.state.filter(|s| s.0 == ts).map(|s| s.1)
    }
}

/// `pose` with its rotation replaced by `r`, turned about `pivot` (board
/// coordinates) so the pivot stays where the camera saw it: a planar PnP
/// pins the board's image, and its rotation error comes with a
/// compensating shift — keeping `t` would move the whole board instead.
pub fn with_rotation(pose: &Pose, r: M3, pivot: V3) -> Pose {
    Pose { r, t: add(pose.t, sub(mat_vec(&pose.r, pivot), mat_vec(&r, pivot))) }
}

// ── the engine's side: all of the above per frame ───────────────────────────

/// Values of the `IMU_STATE` header slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImuState {
    /// Disabled, or no gyroscope samples arriving.
    Off = 0,
    /// Collecting frame pairs for the calibration.
    Collecting = 1,
    /// A calibration is in use.
    Calibrated = 2,
    /// The last solve was rejected; still collecting.
    Rejected = 3,
    /// The camera's clock could not be related to the sensors'.
    NoClock = 4,
}

/// One posed frame as the board saw it.
#[derive(Clone, Copy, Debug)]
pub struct BoardObs {
    pub r: M3,
    pub reproj_rms: f64,
    pub corners: usize,
    /// All the board has.
    pub board_corners: usize,
    /// IPPE margin; `None` when the iterative fallback solved the pose.
    pub margin: Option<f64>,
}

/// For the header.
#[derive(Clone, Copy, Debug)]
pub struct ImuStatus {
    pub rate_hz: f64,
    pub state: ImuState,
    /// Calibration progress 0–1 (1 once calibrated).
    pub progress: f64,
    pub disagreement_deg: Option<f64>,
    pub tilt_error_deg: Option<f64>,
    /// The fit of the calibration in use, or of the last attempt (degrees).
    pub rms_deg: f64,
}

/// One-shot events since the last [`Inertial::take_events`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImuEvents {
    pub calib_saved: bool,
    pub message: bool,
}

/// The gyro for the engine: samples in, calibration, the per-frame check,
/// the prediction for the branch choice, smoothing, recording.
pub struct Inertial {
    cfg: ImuCfg,
    dir: PathBuf,
    camera_id: String,
    source: String,
    gyro: GyroBuffer,
    frames_without_gyro: u32,
    base: Option<i64>,
    /// Added to the offsets searched when the clock base could not be
    /// decided between two close guesses.
    extra_range_ns: f64,
    calib: Option<ImuCalib>,
    /// The kind of frame times this session runs on ([`Inertial::frame_time`]);
    /// `None` until a frame's exposure is known, sensor timestamps meanwhile.
    kind: Option<FrameTime>,
    /// The last frame's mid-exposure time less its sensor timestamp (ns), as
    /// known last.
    shift_ns: Option<i64>,
    /// Those of the good frames since the pairs were last forgotten: their
    /// sum (ns), how many, and whether every one was known — the translation
    /// of an offset solved on one kind of frame time into the other.
    shifts: (f64, usize, bool),
    active: Option<Active>,
    loaded: bool,
    calibrator: Calibrator,
    new_pairs: usize,
    check: RotationCheck,
    smoother: Smoother,
    disagreement: Option<f64>,
    accel: AccelBuffer,
    board_down: BoardDown,
    tilt_error: Option<f64>,
    /// Since when the poses the gyro agrees with all contradict gravity.
    contradicted_since: Option<i64>,
    state: ImuState,
    progress: f64,
    rms_deg: f64,
    note: String,
    events: ImuEvents,
    recorder: Option<(ImuRecorder, PathBuf)>,
    record_note: String,
    configured: bool,
}

impl Default for Inertial {
    fn default() -> Self {
        Self::new()
    }
}

impl Inertial {
    /// Gyro history kept: the bridged dropouts plus the calibration's windows.
    const SPAN_NS: i64 = 6_000_000_000;
    /// A calibration attempt (or, calibrated, a check of it) per this many new pairs.
    const ATTEMPT_EVERY: usize = 15;
    /// Pairs a calibration in use is checked on: the newest.
    const VERIFY_PAIRS: usize = 120;
    /// Frames without a gyro sample before the gyro counts as off.
    const STALE_FRAMES: u32 = 30;
    /// The newest gyro sample relative to a frame being processed, under the
    /// right clock base: a little behind it at most (the gyro's delivery
    /// latency) or ahead (the frame waited for the processing thread).
    const LEAD_NS: i64 = 500_000_000;
    const LAG_NS: i64 = 2_000_000_000;
    /// Poses that contradict gravity for this long while the gyro agrees with
    /// them and they are not ambiguous: the board was moved, not they are wrong.
    const BOARD_MOVED_NS: i64 = 2_000_000_000;

    pub fn new() -> Self {
        Inertial {
            cfg: ImuCfg::default(),
            dir: PathBuf::new(),
            camera_id: String::new(),
            source: String::new(),
            gyro: GyroBuffer::new(Self::SPAN_NS),
            frames_without_gyro: u32::MAX,
            base: None,
            extra_range_ns: 0.0,
            calib: None,
            kind: None,
            shift_ns: None,
            shifts: (0.0, 0, true),
            active: None,
            loaded: false,
            calibrator: Calibrator::default(),
            new_pairs: 0,
            check: RotationCheck::default(),
            smoother: Smoother::default(),
            disagreement: None,
            accel: AccelBuffer::default(),
            board_down: BoardDown::default(),
            tilt_error: None,
            contradicted_since: None,
            state: ImuState::Off,
            progress: 0.0,
            rms_deg: f64::NAN,
            note: String::new(),
            events: ImuEvents::default(),
            recorder: None,
            record_note: String::new(),
            configured: false,
        }
    }

    /// Apply the configuration; another camera, timestamp source or files
    /// directory starts over from that camera's saved calibration.
    pub fn configure(&mut self, dir: &Path, camera_id: &str, timestamp_source: &str, cfg: &ImuCfg) {
        let bmm_moved = match (self.cfg.boot_minus_mono_ns, cfg.boot_minus_mono_ns) {
            (Some(a), Some(b)) => (a - b).abs() > 10_000_000,
            (a, b) => a.is_some() != b.is_some(),
        };
        let fresh = !self.configured || dir != self.dir || camera_id != self.camera_id || timestamp_source != self.source;
        self.cfg = cfg.clone();
        if fresh || bmm_moved {
            self.base = None;
            self.forget_pairs();
        }
        if fresh {
            self.configured = true;
            self.dir = dir.to_path_buf();
            self.camera_id = camera_id.to_string();
            self.source = timestamp_source.to_string();
            self.kind = None;
            self.shift_ns = None;
            self.calib = load_imu_calib(dir, camera_id, timestamp_source);
            self.loaded = self.calib.is_some();
            self.active = self.calib.as_ref().map(|c| Active { r_ci: c.r_ci(), offset_ns: c.offset_ms * 1e6, bias: c.gyro_bias_rad_s });
            self.rms_deg = self.calib.as_ref().map_or(f64::NAN, |c| c.rms_deg);
            self.note.clear();
        }
        self.events.message = true;
    }

    /// The time to give a frame at ([`Inertial::hints`], [`Inertial::observe`],
    /// [`Inertial::angular_velocity`], [`Inertial::smoothed`]): its sensor
    /// timestamp `sensor_ns`, or `mid_ns`, the middle of its board's exposure
    /// when the frame's exposure is known. One kind for the session: sensor
    /// timestamps until the first frame with `mid_ns`, which decides — the
    /// middle of the exposure unless the calibration in use has no offset for
    /// it (one solved on sensor timestamps without the frames' exposure is
    /// used on them, as it was solved). From then on the kind holds: a frame
    /// without `mid_ns` in a mid-exposure session is taken at the last known
    /// time from its timestamp to its board's mid-exposure, and a calibration
    /// is never put aside for the kind of a frame. Pairs collected before the
    /// decision, on sensor timestamps, are forgotten when it is the middle of
    /// the exposure: a few frames whose capture result came late.
    pub fn frame_time(&mut self, sensor_ns: i64, mid_ns: Option<i64>) -> i64 {
        if let Some(m) = mid_ns {
            self.shift_ns = Some(m - sensor_ns);
            if self.kind.is_none() {
                let mid = self.calib.as_ref().is_none_or(|c| c.mid_exposure_offset_ms.is_some());
                self.kind = Some(if mid { FrameTime::MidExposure } else { FrameTime::Sensor });
                if mid {
                    self.forget_pairs();
                    if let (Some(c), Some(a)) = (&self.calib, &mut self.active) {
                        a.offset_ns = c.mid_exposure_offset_ms.unwrap_or(c.offset_ms) * 1e6;
                    }
                }
                self.events.message = true;
            }
        }
        match self.kind {
            Some(FrameTime::MidExposure) => sensor_ns + self.shift_ns.unwrap_or(0),
            _ => sensor_ns,
        }
    }

    /// The kind of frame times the session runs on; `None` until a frame's
    /// exposure was known (sensor timestamps meanwhile).
    pub fn time_kind(&self) -> Option<FrameTime> {
        self.kind
    }

    fn forget_pairs(&mut self) {
        self.calibrator.clear();
        self.new_pairs = 0;
        self.shifts = (0.0, 0, true);
        self.check.reset();
        self.smoother.reset();
    }

    /// Samples of one kind ([`KIND_GYRO`], [`KIND_ACCEL`]): timestamps (ns,
    /// CLOCK_BOOTTIME) and x, y, z interleaved.
    pub fn push(&mut self, kind: i32, ts: &[i64], xyz: &[f32]) {
        let n = ts.len().min(xyz.len() / 3);
        for i in 0..n {
            let v = [xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]];
            if kind == KIND_GYRO {
                self.gyro.push(ts[i], v.map(f64::from));
            } else if kind == KIND_ACCEL {
                self.accel.push(ts[i], v.map(f64::from));
            }
            let failed = match &mut self.recorder {
                Some((r, _)) => r.write(kind as u32, ts[i], v).err(),
                None => None,
            };
            if let Some(e) = failed {
                self.recorder = None;
                self.record_note = format!("imu.bin stopped: {e}");
                self.events.message = true;
            }
        }
        if kind == KIND_GYRO && n > 0 {
            self.frames_without_gyro = 0;
        }
    }

    /// Settle how the camera's clock maps onto the sensors' (`base`).
    fn update_base(&mut self, ts: i64) {
        let Some(newest) = self.gyro.newest() else { return };
        let plausible = |h: i64| (-Self::LEAD_NS..=Self::LAG_NS).contains(&(newest - (ts + h)));
        if self.base.is_some_and(plausible) {
            return;
        }
        let bmm = self.cfg.boot_minus_mono_ns.unwrap_or(0);
        let (base, extra) = if self.source == SOURCE_REALTIME {
            (Some(0).filter(|&h| plausible(h)), 0.0)
        } else {
            // not REALTIME: on most such phones the camera stamps CLOCK_MONOTONIC;
            // which one shows in where the gyro's newest sample falls
            match (plausible(0), plausible(bmm)) {
                (true, true) => (Some(0), bmm.abs() as f64),
                (true, false) => (Some(0), 0.0),
                (false, true) => (Some(bmm), 0.0),
                (false, false) => (None, 0.0),
            }
        };
        if base != self.base {
            // the pairs and references were stamped against the old mapping
            self.forget_pairs();
            self.events.message = true;
        }
        self.base = base;
        self.extra_range_ns = extra;
    }

    fn gyro_live(&self) -> bool {
        self.cfg.enabled && self.frames_without_gyro <= Self::STALE_FRAMES && self.gyro.newest().is_some()
    }

    /// Down in the camera's axes at `ts` (camera clock), by the accelerometer;
    /// `None` until the calibration ties its axes to the camera's.
    fn down_cam(&self, ts: i64) -> Option<V3> {
        let (a, base) = (self.active?, self.base?);
        if !self.cfg.enabled {
            return None;
        }
        self.accel.down(ts as f64 + base as f64 + a.offset_ns).map(|d| mat_vec(&a.r_ci, d))
    }

    /// What the sensors know about the frame at `ts` before its pose is solved.
    pub fn hints(&self, ts: i64) -> Hints {
        Hints { rotation: self.predict(ts), down: self.board_down.down().zip(self.down_cam(ts)) }
    }

    /// The board is about to be moved (a calibration asks for it): where down
    /// is in its frame will not hold.
    pub fn board_moves(&mut self) {
        self.board_down.forget();
        self.contradicted_since = None;
    }

    /// The tilt of the last frame's pose against gravity (degrees); `None`
    /// uncalibrated, not learned yet, or while the phone is being pushed.
    pub fn tilt_error_deg(&self) -> Option<f64> {
        self.tilt_error
    }

    /// The camera's mean angular velocity (rad/s, in its own frame) over
    /// `ts ± half_ns` (camera clock), by the gyro; `None` uncalibrated or
    /// without samples around it. The rate a frame's rows turned at.
    pub fn angular_velocity(&self, ts: i64, half_ns: i64) -> Option<V3> {
        let (a, base) = (self.active?, self.base?);
        if !self.gyro_live() {
            return None;
        }
        let h = half_ns.max(1_000_000);
        let turn = cam_turn(self.gyro.samples(), &a, base, ts - h, ts + h)?;
        Some(scale(q_log(quat_from_mat(&turn)), 1e9 / (2 * h) as f64))
    }

    /// The board→camera rotation the gyro predicts for the frame at `ts`
    /// (camera clock), from the last trusted one: for the IPPE branch choice.
    pub fn predict(&self, ts: i64) -> Option<M3> {
        let (a, base) = (self.active?, self.base?);
        if !self.gyro_live() {
            return None;
        }
        let g = self.gyro.samples();
        self.check.predict(ts, |t0, t1| cam_turn(g, &a, base, t0, t1))
    }

    /// One processed frame (camera clock) and its pose, if the board was seen.
    pub fn observe(&mut self, ts: i64, obs: Option<&BoardObs>) {
        self.disagreement = None;
        self.tilt_error = None;
        self.frames_without_gyro = self.frames_without_gyro.saturating_add(1);
        if !self.cfg.enabled || self.gyro.newest().is_none() {
            return self.set_state(ImuState::Off);
        }
        self.update_base(ts);
        if !self.gyro_live() {
            return self.set_state(ImuState::Off);
        }
        let Some(base) = self.base else { return self.set_state(ImuState::NoClock) };
        if let Some(o) = obs {
            let c = &self.cfg;
            let good = o.corners >= c.min_corners.min(o.board_corners * 2 / 3)
                && o.corners >= 4
                && o.reproj_rms <= c.max_reproj_px
                && o.margin.is_some_and(|m| m >= c.min_margin);
            let mut agrees = false;
            if let Some(a) = self.active {
                let g = self.gyro.samples();
                let rel = |t0: i64, t1: i64| cam_turn(g, &a, base, t0, t1);
                let v = self.check.step(ts, o.r, o.margin, self.cfg.disagree_deg, rel);
                self.disagreement = v.disagreement_deg;
                agrees = v.trusted && !v.reanchored && v.disagreement_deg.is_some();
                if self.cfg.smooth {
                    if v.reanchored {
                        self.smoother.reset();
                    }
                    self.smoother.update(ts, o.r, v.trusted, self.cfg.smooth_tau_s, self.cfg.disagree_deg, rel);
                }
            }
            if let Some(down) = self.down_cam(ts) {
                self.tilt_error = self.board_down.error_deg(&o.r, down);
                if good && agrees {
                    self.board_down.learn(&o.r, down);
                }
                // learning anew asks for more than the scan gate does; without this, frames
                // good enough to scan by, but not to learn from, would be held back for good
                let contradicts = self.tilt_error.is_some_and(|e| e > crate::gravity::CONTRADICTS_DEG);
                if !contradicts {
                    self.contradicted_since = None;
                } else if agrees && o.margin.is_some_and(|m| m >= 3.0) {
                    let since = *self.contradicted_since.get_or_insert(ts);
                    if ts - since >= Self::BOARD_MOVED_NS || ts < since {
                        self.board_moves();
                        self.tilt_error = None;
                    }
                }
            }
            if good {
                self.calibrator.add_frame(ts, o.r);
                let (sum, n, known) = self.shifts;
                self.shifts = (sum + self.shift_ns.unwrap_or(0) as f64, n + 1, known && self.shift_ns.is_some());
            }
        }
        let window = self.cfg.max_offset_ms * 1e6 + self.extra_range_ns;
        let added = self.calibrator.collect(&self.gyro, base, window);
        self.new_pairs += added;
        if added > 0 && self.active.is_none() {
            self.progress = self.readiness().0;
        }
        if added > 0 && self.new_pairs >= Self::ATTEMPT_EVERY {
            self.new_pairs = 0;
            if self.active.is_some() { self.verify(base) } else { self.attempt(base) }
        }
        let state = match (&self.active, self.state) {
            (Some(_), _) => ImuState::Calibrated,
            (None, ImuState::Rejected) => ImuState::Rejected,
            (None, _) => ImuState::Collecting,
        };
        self.set_state(state);
    }

    fn set_state(&mut self, s: ImuState) {
        if s != self.state {
            self.state = s;
            self.events.message = true;
        }
    }

    /// Progress 0–1 towards an attempt, and the excitation so far.
    fn readiness(&self) -> (f64, [f64; 3]) {
        let pairs = self.calibrator.pairs();
        let spread = spread_deg(pairs.iter().map(|p| q_log(quat_from_mat(&p.r_c))));
        let c = &self.cfg;
        let p = (pairs.len() as f64 / c.min_pairs.max(1) as f64).min(spread[1] / c.min_spread_deg.max(1e-6));
        (p.clamp(0.0, 1.0), spread)
    }

    fn attempt(&mut self, base: i64) {
        let (progress, spread) = self.readiness();
        let n = self.calibrator.pairs().len();
        if progress < 1.0 {
            self.note = format!(
                "{n}/{} pairs, turn {:.1}/{:.1}° about a second axis — turn the phone about different axes with the board in view",
                self.cfg.min_pairs, spread[1], self.cfg.min_spread_deg
            );
            self.events.message = true;
            return;
        }
        let half = self.cfg.max_offset_ms * 1e6 + self.extra_range_ns;
        let sol = solve(self.calibrator.pairs(), base, half, [0.0; 3]);
        if let Some(s) = &sol {
            self.rms_deg = s.rms_deg;
        }
        let c = &self.cfg;
        let verdict = match sol {
            None => Err("no fit".to_string()),
            Some(s) if s.at_edge => Err(format!("time offset beyond ±{:.0} ms", half * 1e-6)),
            Some(s) if s.rms_deg > c.max_rms_deg => Err(format!("rms {:.2}° > {:.2}°", s.rms_deg, c.max_rms_deg)),
            Some(s) if s.inliers < c.min_pairs || s.spread_deg[1] < c.min_spread_deg => {
                Err(format!("{} consistent pairs, {:.1}° about a second axis", s.inliers, s.spread_deg[1]))
            }
            Some(s) if axis_alignment_deg(&s.r_ci) > 10.0 => {
                Err(format!("camera turned {:.0}° off the phone's axes", axis_alignment_deg(&s.r_ci)))
            }
            Some(s) => Ok(s),
        };
        match verdict {
            Err(why) => {
                self.state = ImuState::Rejected;
                self.note = format!("calibration rejected ({why}) — keep turning");
            }
            Ok(s) => {
                // the offset on the kind of time it was solved on, and translated into the other by the
                // mean time from the frames' timestamps to their boards' mid-exposure, where that is known
                let solved_ms = s.offset_ns * 1e-6;
                let (sum, n, known) = self.shifts;
                let shift_ms = (known && n > 0).then(|| sum / n as f64 * 1e-6);
                let (offset_ms, mid_exposure_offset_ms) = match (self.kind, shift_ms) {
                    (Some(FrameTime::MidExposure), Some(d)) => (solved_ms + d, Some(solved_ms)),
                    (Some(FrameTime::MidExposure), None) => (solved_ms + self.shift_ns.unwrap_or(0) as f64 * 1e-6, Some(solved_ms)),
                    (_, d) => (solved_ms, d.map(|d| solved_ms - d)),
                };
                let calib = ImuCalib {
                    q_ci_wxyz: quat_from_mat(&s.r_ci),
                    offset_ms,
                    gyro_bias_rad_s: s.bias,
                    rms_deg: s.rms_deg,
                    pairs: s.inliers,
                    spread_deg: s.spread_deg,
                    timestamp_source: self.source.clone(),
                    saved_unix_s: SystemTime::now().duration_since(UNIX_EPOCH).ok().map(|d| d.as_secs_f64()),
                    mid_exposure_offset_ms,
                };
                let saved = save_imu_calib(&self.dir, &self.camera_id, &calib);
                self.note = match saved {
                    Ok(()) => "SAVED".to_string(),
                    Err(e) => format!("solved but NOT saved: {e}"),
                };
                self.active = Some(Active { r_ci: s.r_ci, offset_ns: s.offset_ns, bias: s.bias });
                self.rms_deg = s.rms_deg;
                self.calib = Some(calib);
                self.loaded = false;
                self.progress = 1.0;
                self.check.reset();
                self.smoother.reset();
                self.events.calib_saved = true;
            }
        }
        self.events.message = true;
    }

    /// Check the calibration in use on the newest pairs: a stale one (a loaded
    /// file the camera no longer fits) is dropped and solved again; a good one
    /// has its bias tracked (it drifts with temperature and the OS's own updates).
    fn verify(&mut self, base: i64) {
        let pairs = self.calibrator.pairs();
        if pairs.len() < self.cfg.min_pairs {
            return;
        }
        let newest = &pairs[pairs.len().saturating_sub(Self::VERIFY_PAIRS)..];
        let Some(a) = self.active else { return };
        let Some((med, db)) = evaluate(newest, base, &a) else { return };
        if med > self.cfg.max_rms_deg {
            self.note = format!("calibration no longer fits (median {med:.2}°) — calibrating again");
            self.active = None;
            self.calib = None;
            self.state = ImuState::Collecting;
            self.check.reset();
            self.smoother.reset();
            self.events.message = true;
            self.attempt(base);
            return;
        }
        if let Some(a) = &mut self.active {
            // half steps: one batch of pairs is noisy
            let b = add(a.bias, scale(db, 0.5));
            if norm(b) <= 0.05 {
                a.bias = b;
            }
        }
    }

    /// The board-vs-gyro rotation disagreement of the frame last observed
    /// (degrees): `None` without a calibration or with nothing to compare
    /// with. Feeds the frame gate.
    pub fn disagreement_deg(&self) -> Option<f64> {
        self.disagreement
    }

    /// `pose` (the frame at `ts`) with the fused rotation, when smoothing is
    /// on and the frame was fused; otherwise `pose` as it is. `pivot`: the
    /// board point to turn about (its centre).
    pub fn smoothed(&self, ts: i64, pose: Pose, pivot: V3) -> Pose {
        if !self.cfg.smooth || self.active.is_none() {
            return pose;
        }
        self.smoother.at(ts).map_or(pose, |r| with_rotation(&pose, r, pivot))
    }

    pub fn take_events(&mut self) -> ImuEvents {
        std::mem::take(&mut self.events)
    }

    pub fn status(&self) -> ImuStatus {
        ImuStatus {
            rate_hz: self.gyro.rate_hz(),
            state: self.state,
            progress: if self.active.is_some() { 1.0 } else { self.progress },
            disagreement_deg: self.disagreement,
            tilt_error_deg: self.tilt_error,
            rms_deg: self.rms_deg,
        }
    }

    pub fn calibration(&self) -> Option<&ImuCalib> {
        self.calib.as_ref()
    }

    /// The bias as tracked now (rad/s).
    pub fn bias(&self) -> Option<V3> {
        self.active.map(|a| a.bias)
    }

    /// The status line.
    pub fn message(&self) -> String {
        let rec = if self.record_note.is_empty() {
            self.recorder.as_ref().map(|(r, _)| format!(" | recording {} samples", r.count())).unwrap_or_default()
        } else {
            format!(" | {}", self.record_note)
        };
        let body = match self.state {
            ImuState::Off if !self.cfg.enabled => "gyroscope not used".to_string(),
            ImuState::Off => "gyroscope: no samples".to_string(),
            ImuState::NoClock => "gyroscope: its clock does not match the camera's (timestamp source not REALTIME)".to_string(),
            ImuState::Calibrated => match (&self.calib, self.active) {
                (Some(c), Some(a)) => format!(
                    "gyro calibrated{}: offset {:.1} ms, rms {:.2}°, bias {:.2} °/s{}",
                    if self.loaded { "" } else { " (new)" },
                    a.offset_ns * 1e-6,
                    c.rms_deg,
                    norm(a.bias).to_degrees(),
                    if self.note.is_empty() || self.loaded { String::new() } else { format!(" — {}", self.note) }
                ),
                _ => "gyro calibrated".to_string(),
            },
            ImuState::Collecting | ImuState::Rejected => {
                let n = self.calibrator.pairs().len();
                if self.note.is_empty() {
                    format!("gyro calibration: {n}/{} pairs — turn the phone slowly with the board in view", self.cfg.min_pairs)
                } else {
                    format!("gyro calibration: {}", self.note)
                }
            }
        };
        format!("{body}{rec}")
    }

    /// Record the samples into `<session>/imu.bin` from now on.
    pub fn start_recording(&mut self, session: &Path) {
        self.stop_recording(true);
        if !self.cfg.record {
            return;
        }
        let meta = json!({
            "camera_id": self.camera_id,
            "camera_timestamp_source": self.source,
            "camera_to_imu_base_ns": self.base,
            "boot_minus_mono_ns": self.cfg.boot_minus_mono_ns,
            "calibration": self.calib,
            "requested_hz": self.cfg.requested_hz,
            "sensors": self.cfg.sensors,
        });
        match ImuRecorder::create(&session.join(imu_record::IMU_FILE), &imu_record::header(meta)) {
            Ok(r) => {
                self.recorder = Some((r, session.to_path_buf()));
                self.record_note.clear();
            }
            Err(e) => self.record_note = format!("imu.bin NOT recorded: {e}"),
        }
        self.events.message = true;
    }

    /// Onto the disk now (the app leaves the screen; the session stays open).
    pub fn flush_recording(&mut self) {
        if let Some((r, _)) = &mut self.recorder
            && let Err(e) = r.flush()
        {
            self.record_note = format!("imu.bin: {e}");
        }
    }

    /// Close the recording; with `keep`, the calibration in use goes next to
    /// it as `imu_calib.json`, without, the session caught nothing and its
    /// IMU files are removed.
    pub fn stop_recording(&mut self, keep: bool) {
        let Some((r, dir)) = self.recorder.take() else { return };
        let path = dir.join(imu_record::IMU_FILE);
        match (keep, r.finish()) {
            (false, _) => {
                let _ = fs::remove_file(&path);
            }
            (true, Err(e)) => self.record_note = format!("imu.bin: {e}"),
            (true, Ok(_)) => {
                if let Some(c) = &self.calib
                    && let Err(e) = save_imu_calib(&dir, &self.camera_id, c)
                {
                    self.record_note = format!("{IMU_CALIB_FILE} NOT written: {e}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{IDENTITY, rodrigues};
    use std::f64::consts::PI;

    fn close(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    /// xorshift + Box–Muller: reproducible noise without a dependency.
    struct Rng(u64);

    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn gauss(&mut self) -> f64 {
            let (u, v) = (self.uniform().max(1e-300), self.uniform());
            (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
        }

        fn vec(&mut self, sigma: f64) -> V3 {
            [self.gauss() * sigma, self.gauss() * sigma, self.gauss() * sigma]
        }
    }

    /// A phone turned by hand over a board: smooth, about all three axes,
    /// ~20–30 °/s, and the gyro that rides on it.
    struct Sim {
        /// Scales the turn about each camera axis (1 = the hand-like default).
        amp: V3,
        r_ci: M3,
        offset_ns: f64,
        bias: V3,
        gyro_sigma: f64,
        board_sigma_deg: f64,
        rng: Rng,
    }

    /// The camera clock's zero of the simulation: far from 0, as on a phone.
    const T0: i64 = 3_600_123_456_789;
    const FRAME_NS: i64 = 33_333_333;
    const GYRO_NS: i64 = 5_000_000;

    impl Sim {
        fn new() -> Sim {
            // a back camera on its side (sensor orientation 90°) plus a few
            // degrees of mounting tolerance
            let p = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
            Sim {
                amp: [1.0, 1.0, 1.0],
                r_ci: mat_mul(&p, &rodrigues([0.03, -0.02, 0.04])),
                offset_ns: 23e6,
                bias: [0.004, -0.006, 0.003],
                gyro_sigma: 0.003,
                board_sigma_deg: 0.08,
                rng: Rng(0x9e37_79b9_7f4a_7c15),
            }
        }

        /// The camera's orientation in the board frame (camera → board) at
        /// `s` seconds.
        fn r_wc(&self, s: f64) -> M3 {
            let a = self.amp;
            let v = [
                a[0] * (0.35 * (1.3 * s).sin() + 0.08 * (3.1 * s).sin()),
                a[1] * 0.30 * (0.9 * s + 1.0).sin(),
                a[2] * 0.25 * (1.7 * s + 2.0).sin(),
            ];
            mat_mul(&rodrigues([PI, 0.0, 0.0]), &rodrigues(v))
        }

        /// The IMU's orientation: `R_wi = R_wc·R_ic = R_wc·R_ci`.
        fn r_wi(&self, s: f64) -> M3 {
            mat_mul(&self.r_wc(s), &self.r_ci)
        }

        /// True body rate of the IMU at `s` seconds.
        fn omega(&self, s: f64) -> V3 {
            let h = 1e-5;
            scale(q_log(quat_from_mat(&mat_mul(&transpose(&self.r_wi(s - h)), &self.r_wi(s + h)))), 0.5 / h)
        }

        /// The accelerometer: the board leans a little, the phone is steady.
        fn accel_at(&mut self, t_imu: i64) -> [f32; 3] {
            let s = (t_imu as f64 - self.offset_ns - T0 as f64) * 1e-9;
            let up = scale(Self::DOWN, -crate::gravity::G / norm(Self::DOWN));
            let a = add(add(mat_t_vec(&self.r_wi(s), up), [0.1, -0.08, 0.12]), self.rng.vec(0.04));
            a.map(|c| c as f32)
        }

        /// Down in the board's frame (its +Z goes into the table).
        const DOWN: V3 = [0.04, -0.07, 1.0];

        fn secs(t_cam: i64) -> f64 {
            (t_cam - T0) as f64 * 1e-9
        }

        /// The gyro sample stamped `t_imu` (IMU clock = camera clock + offset).
        fn gyro_at(&mut self, t_imu: i64) -> [f32; 3] {
            let s = (t_imu as f64 - self.offset_ns - T0 as f64) * 1e-9;
            let w = add(add(self.omega(s), self.bias), self.rng.vec(self.gyro_sigma));
            w.map(|c| c as f32)
        }

        /// The board→camera rotation the board pose reports at `t_cam`.
        fn board(&mut self, t_cam: i64) -> M3 {
            let noise = rodrigues(self.rng.vec(self.board_sigma_deg.to_radians()));
            mat_mul(&noise, &self.truth(t_cam))
        }

        fn truth(&self, t_cam: i64) -> M3 {
            transpose(&self.r_wc(Self::secs(t_cam)))
        }
    }

    /// Drives an [`Inertial`] like the engine does: the gyro up to a little
    /// past each frame, then the frame.
    struct Run {
        sim: Sim,
        imu: Inertial,
        next_gyro: i64,
        frame: i64,
        dir: PathBuf,
    }

    impl Run {
        fn new(name: &str) -> Run {
            let dir = std::env::temp_dir().join(format!("es-imu-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let mut imu = Inertial::new();
            imu.configure(&dir, "0", SOURCE_REALTIME, &ImuCfg::default());
            let sim = Sim::new();
            let next_gyro = T0 + sim.offset_ns as i64 - 1_000_000_000;
            Run { sim, imu, next_gyro, frame: 0, dir }
        }

        fn feed_gyro_until(&mut self, t_imu: i64) {
            let (mut ts, mut xyz, mut acc) = (Vec::new(), Vec::new(), Vec::new());
            while self.next_gyro <= t_imu {
                // ±0.2 ms of delivery jitter in the stamps
                let jitter = ((self.sim.rng.uniform() - 0.5) * 4e5) as i64;
                let t = self.next_gyro + jitter;
                ts.push(t);
                xyz.extend(self.sim.gyro_at(t));
                acc.extend(self.sim.accel_at(t));
                self.next_gyro += GYRO_NS;
            }
            self.imu.push(KIND_GYRO, &ts, &xyz);
            self.imu.push(KIND_ACCEL, &ts, &acc);
        }

        /// The next frame's timestamp; the gyro is fed to 60 ms past it.
        fn advance(&mut self) -> i64 {
            let t = T0 + self.frame * FRAME_NS;
            self.frame += 1;
            self.feed_gyro_until(t + self.sim.offset_ns as i64 + 60_000_000);
            t
        }

        fn good(r: M3) -> BoardObs {
            BoardObs { r, reproj_rms: 0.3, corners: 40, board_corners: 49, margin: Some(12.0) }
        }

        /// Frames with the board in view until calibrated (or `max` frames).
        fn calibrate(&mut self, max: usize) -> bool {
            for _ in 0..max {
                let t = self.advance();
                let r = self.sim.board(t);
                self.imu.observe(t, Some(&Self::good(r)));
                if self.imu.status().state == ImuState::Calibrated {
                    return true;
                }
            }
            false
        }
    }

    fn turn(r: M3) -> Hints {
        Hints { rotation: Some(r), down: None }
    }

    impl Drop for Run {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn gravity_catches_a_wrong_tilt_the_gyro_has_come_to_believe() {
        let mut run = Run::new("gravity");
        assert!(run.calibrate(1800), "{}", run.imu.message());
        let mut worst: f64 = 0.0;
        for i in 0..300 {
            let t = run.advance();
            let r = run.sim.board(t);
            run.imu.observe(t, Some(&Run::good(r)));
            match run.imu.tilt_error_deg() {
                Some(e) => worst = worst.max(e),
                None => assert!(i < 60, "down is not learned by frame {i}"),
            }
        }
        assert!(worst < 2.5, "a right pose is {worst:.1} deg off gravity");
        // the board comes back on the wrong branch and stays there: the gyro gives in
        let flip = rodrigues([0.35, 0.1, 0.0]);
        for i in 0..20 {
            let t = run.advance();
            let r = mat_mul(&flip, &run.sim.board(t));
            run.imu.observe(t, Some(&Run::good(r)));
            assert!(run.imu.tilt_error_deg().unwrap() > 10.0, "frame {i}");
        }
        assert!(run.imu.disagreement_deg().unwrap() < 1.0, "the gyro alone has come to agree");
        // and it names the right branch when asked before the pose
        let t = run.advance();
        let truth = run.sim.truth(t);
        let wrong = mat_mul(&flip, &truth);
        let by_gravity = Hints { rotation: None, ..run.imu.hints(t) };
        assert_eq!(choose_branch(&[(wrong, 0.30), (truth, 0.33)], Some(&wrong), &by_gravity).unwrap().0, 1);
    }

    #[test]
    fn a_board_that_was_moved_does_not_hold_the_scan_back_for_good() {
        // propped up by 8 deg, and then seen only as well as the scan gate asks, or from a phone that keeps still
        for (name, corners, margin, still) in
            [("few corners", 16, 12.0, false), ("low margin", 30, 3.5, false), ("phone still", 30, 12.0, true), ("plain", 30, 12.0, false)]
        {
            let mut run = Run::new("moved");
            assert!(run.calibrate(1800), "{}", run.imu.message());
            for _ in 0..200 {
                let t = run.advance();
                let r = run.sim.board(t);
                run.imu.observe(t, Some(&Run::good(r)));
            }
            assert!(run.imu.tilt_error_deg().is_some());
            if still {
                run.sim.amp = [0.0; 3];
            }
            let lift = rodrigues([0.14, 0.0, 0.0]);
            let mut held = 0;
            for _ in 0..600 {
                let t = run.advance();
                let r = mat_mul(&run.sim.board(t), &lift);
                run.imu.observe(t, Some(&BoardObs { corners, board_corners: 35, margin: Some(margin), ..Run::good(r) }));
                held += run.imu.tilt_error_deg().is_some_and(|e| e > 5.0) as u32;
            }
            assert!((1..=75).contains(&held), "{name}: {held} of 600 frames held back");
        }
    }

    #[test]
    fn the_small_board_is_enough_to_calibrate_on() {
        let mut run = Run::new("a4");
        for _ in 0..1800 {
            let t = run.advance();
            let r = run.sim.board(t);
            run.imu.observe(t, Some(&BoardObs { corners: 12, board_corners: 15, ..Run::good(r) }));
        }
        assert_eq!(run.imu.status().state, ImuState::Calibrated, "{}", run.imu.message());
    }

    #[test]
    fn quaternion_exp_log_and_composition() {
        for v in [[0.3, -0.2, 0.9], [1e-9, 2e-9, 0.0], [0.0, 3.0, 0.1], [0.0, 0.0, 0.0]] {
            let q = q_exp(v);
            assert!(close(q.iter().map(|c| c * c).sum::<f64>(), 1.0, 1e-12));
            assert!(norm(sub(q_log(q), v)) < 1e-9, "{v:?}");
            assert!(rotation_distance(&mat_from_quat(q), &rodrigues(v)) < 1e-7);
        }
        let (a, b) = (q_exp([0.2, 0.1, -0.4]), q_exp([-0.5, 0.3, 0.2]));
        let m = mat_mul(&mat_from_quat(a), &mat_from_quat(b));
        assert!(rotation_distance(&m, &mat_from_quat(q_mul(a, b))) < 1e-7);
    }

    #[test]
    fn integration_is_accurate_at_200_hz() {
        // constant rate: exact
        let w = [0.4, -0.2, 0.7];
        let s: Vec<GyroSample> = (0..=200).map(|k| GyroSample { t_ns: T0 + k * GYRO_NS, w }).collect();
        let (t0, t1) = (T0 as f64 + 1.3e6, T0 as f64 + 0.9137e9);
        let q = integrate(&s, t0, t1, [0.0; 3]).unwrap();
        assert!(norm(sub(q_log(q), scale(w, (t1 - t0) * 1e-9))) < 1e-9);
        // reversed interval = the inverse turn; a bias is taken off every sample
        let back = integrate(&s, t1, t0, [0.0; 3]).unwrap();
        assert!(norm(q_log(q_mul(q, back))) < 1e-12);
        let qb = integrate(&s, t0, t1, w).unwrap();
        assert!(norm(q_log(qb)) < 1e-12);

        // a hand-like coning motion (non-commuting axes) at 200 Hz against
        // the truth from the orientation itself
        let sim = Sim::new();
        let samples: Vec<GyroSample> = (0..=400)
            .map(|k| {
                let t = T0 + k * GYRO_NS;
                GyroSample { t_ns: t, w: sim.omega((t - T0) as f64 * 1e-9) }
            })
            .collect();
        let (a, b) = (0.237, 1.811);
        let q = integrate(&samples, T0 as f64 + a * 1e9, T0 as f64 + b * 1e9, [0.0; 3]).unwrap();
        let truth = mat_mul(&transpose(&sim.r_wi(a)), &sim.r_wi(b));
        let err = rotation_distance(&truth, &mat_from_quat(q)).to_degrees();
        assert!(err < 0.01, "integration error {err}°");
        // the prefix form agrees with the direct walk
        let pre = Preint::new(&samples, [0.0; 3]);
        let qp = pre.between(T0 as f64 + a * 1e9, T0 as f64 + b * 1e9);
        assert!(norm(q_log(q_mul(q_conj(q), qp))) < 1e-10);

        // coverage: past the ends by more than the allowance, or across a gap
        assert!(integrate(&samples, T0 as f64 - 40e6, T0 as f64 + 1e9, [0.0; 3]).is_none());
        assert!(integrate(&samples, T0 as f64 - 20e6, T0 as f64 + 1e9, [0.0; 3]).is_some());
        let mut gap = samples.clone();
        gap.retain(|g| !(T0 + 500_000_000..T0 + 600_000_000).contains(&g.t_ns));
        assert!(integrate(&gap, T0 as f64, T0 as f64 + 1e9, [0.0; 3]).is_none());
        assert!(integrate(&gap, T0 as f64, T0 as f64 + 4e8, [0.0; 3]).is_some());
    }

    #[test]
    fn horn_recovers_a_rotation_from_axis_pairs() {
        let r = rodrigues([0.4, -1.1, 2.0]);
        let a: Vec<V3> = [[1.0, 0.0, 0.0], [0.0, 0.5, 0.1], [0.2, -0.3, 0.7], [0.0, 0.0, 0.05]].to_vec();
        let got = horn(a.iter().map(|v| (*v, mat_vec(&r, *v), 1.0))).unwrap();
        assert!(rotation_distance(&got, &r) < 1e-9);
        // two directions are enough (the vectors span a plane)
        let got = horn(a[..2].iter().map(|v| (*v, mat_vec(&r, *v), 1.0))).unwrap();
        assert!(rotation_distance(&got, &r) < 1e-9);
        assert!(horn(std::iter::empty()).is_none());
    }

    #[test]
    fn axis_alignment_measures_mounting() {
        let p = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
        assert!(axis_alignment_deg(&p) < 1e-6);
        assert!(close(axis_alignment_deg(&mat_mul(&p, &rodrigues([0.0, 0.05, 0.0]))), 0.05f64.to_degrees(), 1e-6));
        assert!(axis_alignment_deg(&rodrigues([0.0, 0.0, PI / 4.0])) > 30.0);
    }

    #[test]
    fn calibration_recovers_rotation_offset_and_bias() {
        let mut run = Run::new("calib");
        assert!(run.calibrate(1800), "not calibrated: {}", run.imu.message());
        let c = run.imu.calibration().unwrap().clone();
        let r_err = rotation_distance(&c.r_ci(), &run.sim.r_ci).to_degrees();
        let off_err = c.offset_ms - run.sim.offset_ns * 1e-6;
        let b_err = norm(sub(c.gyro_bias_rad_s, run.sim.bias)).to_degrees();
        eprintln!(
            "after {} frames: R_ci {r_err:.3}°, offset {:.2} ms (err {off_err:.2}), bias err {b_err:.3} °/s of {:.2}, rms {:.3}°, {} pairs, spread {:?}",
            run.frame,
            c.offset_ms,
            norm(run.sim.bias).to_degrees(),
            c.rms_deg,
            c.pairs,
            c.spread_deg
        );
        assert!(r_err < 0.5, "R_ci off by {r_err}°");
        assert!(off_err.abs() < 2.0, "offset off by {off_err} ms");
        assert!(b_err < 0.15, "bias off by {b_err} °/s");
        assert!(c.rms_deg < 0.5 && c.plausible());
        assert!(run.imu.take_events().calib_saved);

        // in use, the bias keeps being tracked from the board
        for _ in 0..600 {
            let t = run.advance();
            let r = run.sim.board(t);
            run.imu.observe(t, Some(&Run::good(r)));
        }
        let tracked = norm(sub(run.imu.bias().unwrap(), run.sim.bias)).to_degrees();
        eprintln!("bias tracked to {tracked:.3} °/s");
        assert!(tracked < 0.08, "tracked bias off by {tracked} °/s");
        // and all the pairs kept solve it tighter still
        let clock = std::time::Instant::now();
        let s = solve(run.imu.calibrator.pairs(), 0, 100e6, [0.0; 3]).unwrap();
        eprintln!("solve over {} pairs: {:.1} ms", run.imu.calibrator.pairs().len(), clock.elapsed().as_secs_f64() * 1e3);
        let (r_err, off_err) = (rotation_distance(&s.r_ci, &run.sim.r_ci).to_degrees(), s.offset_ns * 1e-6 - 23.0);
        let b_err = norm(sub(s.bias, run.sim.bias)).to_degrees();
        eprintln!("{} pairs: R_ci {r_err:.3}°, offset err {off_err:.2} ms, bias err {b_err:.3} °/s, rms {:.3}°", s.inliers, s.rms_deg);
        assert!(r_err < 0.2 && off_err.abs() < 1.0 && b_err < 0.05 && !s.at_edge);
        // saved for this camera (JSON keeps the numbers to the last digit or
        // so), ignored for another or another clock
        let same = |a: &ImuCalib| {
            norm(sub(q_log(q_mul(q_conj(a.q_ci_wxyz), c.q_ci_wxyz)), [0.0; 3])) < 1e-12
                && close(a.offset_ms, c.offset_ms, 1e-12)
                && norm(sub(a.gyro_bias_rad_s, c.gyro_bias_rad_s)) < 1e-15
                && a.pairs == c.pairs
        };
        assert!(same(&load_imu_calib(&run.dir, "0", SOURCE_REALTIME).unwrap()));
        assert!(load_imu_calib(&run.dir, "1", SOURCE_REALTIME).is_none());
        assert!(load_imu_calib(&run.dir, "0", "unknown").is_none());
        // and a new engine starts from it
        let mut again = Inertial::new();
        again.configure(&run.dir, "0", SOURCE_REALTIME, &ImuCfg::default());
        assert!(same(again.calibration().unwrap()));
    }

    #[test]
    fn calibration_waits_for_two_axes() {
        // turning about one axis only leaves R_ci free about it
        let mut run = Run::new("one-axis");
        run.sim.amp = [0.0, 0.0, 2.0];
        for _ in 0..900 {
            let t = run.advance();
            let r = run.sim.board(t);
            run.imu.observe(t, Some(&Run::good(r)));
        }
        assert_ne!(run.imu.status().state, ImuState::Calibrated);
        assert!(run.imu.status().progress < 1.0, "{}", run.imu.message());
    }

    #[test]
    fn disagreement_flags_an_injected_flip_and_not_the_frame_after() {
        let mut run = Run::new("flip");
        assert!(run.calibrate(1800), "{}", run.imu.message());
        let mut normal = Vec::new();
        for i in 0..60 {
            let t = run.advance();
            let mut r = run.sim.board(t);
            if i == 40 {
                // the other IPPE branch: the board's tilt mirrored, ~15° away
                r = mat_mul(&rodrigues([15f64.to_radians(), 0.0, 0.0]), &r);
            }
            run.imu.observe(t, Some(&Run::good(r)));
            let Some(d) = run.imu.disagreement_deg() else {
                // the first frame after the calibration is the first reference
                assert_eq!(i, 0, "calibrated: every frame is checked");
                continue;
            };
            if i == 40 {
                assert!(d > 10.0, "the flip went unnoticed: {d}°");
            } else {
                normal.push(d);
            }
        }
        let worst = normal.iter().cloned().fold(0.0, f64::max);
        assert!(worst < 1.0, "a normal frame disagreed by {worst}°");
    }

    #[test]
    fn a_wrong_first_reference_is_replaced() {
        let mut run = Run::new("reanchor");
        assert!(run.calibrate(1800));
        // the board lost for 4 s (longer than the gyro bridges)…
        for _ in 0..120 {
            let t = run.advance();
            run.imu.observe(t, None);
        }
        // …and first seen again on the wrong branch
        let t = run.advance();
        let wrong = mat_mul(&rodrigues([0.0, 20f64.to_radians(), 0.0]), &run.sim.board(t));
        run.imu.observe(t, Some(&Run::good(wrong)));
        let mut flagged = 0;
        for _ in 0..10 {
            let t = run.advance();
            let r = run.sim.board(t);
            run.imu.observe(t, Some(&Run::good(r)));
            flagged += run.imu.disagreement_deg().is_some_and(|d| d > 2.5) as usize;
        }
        assert!(flagged < RotationCheck::RUN_FRAMES, "{flagged} correct frames flagged after the wrong anchor");
        assert!(run.imu.disagreement_deg().unwrap() < 1.0);
    }

    #[test]
    fn prediction_bridges_a_board_dropout_and_picks_the_branch() {
        let mut run = Run::new("dropout");
        assert!(run.calibrate(1800));
        for _ in 0..5 {
            let t = run.advance();
            let r = run.sim.board(t);
            run.imu.observe(t, Some(&Run::good(r)));
        }
        // 2 s without the board while the phone keeps turning
        for _ in 0..60 {
            let t = run.advance();
            run.imu.observe(t, None);
        }
        let t = run.advance();
        let truth = run.sim.truth(t);
        let pred = run.imu.predict(t).expect("the gyro bridges 2 s");
        let err = rotation_distance(&pred, &truth).to_degrees();
        let turned = rotation_distance(&run.imu.check.reference().unwrap().1, &truth).to_degrees();
        eprintln!("after a 2 s dropout: prediction {err:.2}° off, the camera turned {turned:.1}°");
        assert!(err < 1.0, "prediction off by {err}°");
        assert!(turned > 5.0, "the test should turn the camera meanwhile");

        // the two branches tie; the previous pose (from before the dropout)
        // is nearer the wrong one, the prediction picks the right one
        let flip = mat_mul(&rodrigues([0.0, 12f64.to_radians(), 0.0]), &truth);
        let cands = [(flip, 0.30), (truth, 0.31)];
        let stale_prev = mat_mul(&rodrigues([0.0, 10f64.to_radians(), 0.0]), &truth);
        assert_eq!(choose_branch(&cands, Some(&stale_prev), &Hints::default()).unwrap().0, 0, "without the gyro: the stale pose wins");
        assert_eq!(choose_branch(&cands, Some(&stale_prev), &turn(pred)).unwrap().0, 1);
    }

    #[test]
    fn branch_choice_rules() {
        let a = rodrigues([0.1, 0.2, 0.3]);
        let b = mat_mul(&rodrigues([0.25, 0.0, 0.0]), &a);
        let near_b = mat_mul(&rodrigues([0.01, 0.0, 0.0]), &b);
        let between = slerp(&a, &b, 0.45);
        // unambiguous: the board's best fit, whatever the gyro says
        let (i, m) = choose_branch(&[(a, 0.3), (b, 1.5)], Some(&near_b), &turn(near_b)).unwrap();
        assert_eq!((i, m.round()), (0, 5.0));
        // a tie: the prediction decides …
        assert_eq!(choose_branch(&[(a, 0.30), (b, 0.33)], None, &turn(near_b)).unwrap().0, 1);
        // … not when it sits between the two: then the previous pose
        assert_eq!(choose_branch(&[(a, 0.30), (b, 0.33)], Some(&near_b), &turn(between)).unwrap().0, 1);
        assert_eq!(choose_branch(&[(a, 0.30), (b, 0.33)], None, &turn(between)).unwrap().0, 0);
        // never a branch fitting more than twice as badly (margin still < 3)
        assert_eq!(choose_branch(&[(a, 0.30), (b, 0.75)], None, &turn(near_b)).unwrap().0, 0);
        // one candidate
        assert_eq!(choose_branch(&[(a, 0.3)], None, &turn(near_b)), Some((0, 99.0)));
        assert_eq!(choose_branch(&[], None, &Hints::default()), None);
    }

    #[test]
    fn smoothing_cuts_board_jitter_without_lag() {
        let mut run = Run::new("smooth");
        assert!(run.calibrate(1800));
        let cfg = ImuCfg { smooth: true, ..ImuCfg::default() };
        run.imu.configure(&run.dir.clone(), "0", SOURCE_REALTIME, &cfg);
        run.sim.board_sigma_deg = 0.3;
        let pivot = [180.0, 180.0, 0.0];
        let (mut raw, mut fused, mut n) = (0.0, 0.0, 0.0);
        for i in 0..300 {
            let t = run.advance();
            let r = run.sim.board(t);
            run.imu.observe(t, Some(&Run::good(r)));
            let pose = Pose { r, t: [-150.0, -150.0, 450.0] };
            let out = run.imu.smoothed(t, pose, pivot);
            // the pivot stays where the camera saw it
            assert!(norm(sub(out.to_cam(pivot), pose.to_cam(pivot))) < 1e-9);
            if i >= 30 {
                let truth = run.sim.truth(t);
                raw += rotation_distance(&r, &truth).powi(2);
                fused += rotation_distance(&out.r, &truth).powi(2);
                n += 1.0;
            }
        }
        let (raw, fused) = ((raw / n).sqrt().to_degrees(), (fused / n).sqrt().to_degrees());
        eprintln!("rotation error rms: board {raw:.3}°, fused {fused:.3}°");
        assert!(fused < 0.6 * raw, "fused {fused}° vs board {raw}°");
        // off by default
        let mut off = Inertial::new();
        off.configure(&run.dir, "0", SOURCE_REALTIME, &ImuCfg::default());
        let pose = Pose { r: IDENTITY, t: [1.0, 2.0, 3.0] };
        assert!(norm(sub(off.smoothed(0, pose, pivot).t, pose.t)) == 0.0);
    }

    #[test]
    fn unknown_timestamp_source_finds_the_monotonic_clock() {
        // the camera stamps CLOCK_MONOTONIC, the sensors CLOCK_BOOTTIME, an
        // hour of deep sleep apart
        let dir = std::env::temp_dir().join(format!("es-imu-clock-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let bmm = 3_600_000_000_000i64;
        let mut imu = Inertial::new();
        imu.configure(&dir, "0", "unknown", &ImuCfg { boot_minus_mono_ns: Some(bmm), ..ImuCfg::default() });
        let t_cam = 50_000_000_000i64;
        let ts: Vec<i64> = (0..40).map(|k| t_cam + bmm - 100_000_000 + k * GYRO_NS).collect();
        imu.push(KIND_GYRO, &ts, &vec![0.0; 120]);
        imu.observe(t_cam, None);
        assert_eq!(imu.base, Some(bmm));
        assert_eq!(imu.status().state, ImuState::Collecting);
        // REALTIME with the gyro an hour away: no shared clock
        let mut rt = Inertial::new();
        rt.configure(&dir, "0", SOURCE_REALTIME, &ImuCfg::default());
        rt.push(KIND_GYRO, &ts, &vec![0.0; 120]);
        rt.observe(t_cam, None);
        assert_eq!(rt.status().state, ImuState::NoClock);
        // no samples at all: off
        let mut none = Inertial::new();
        none.configure(&dir, "0", SOURCE_REALTIME, &ImuCfg::default());
        none.observe(t_cam, None);
        assert_eq!(none.status().state, ImuState::Off);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn calibration_file_keeps_every_camera_and_refuses_nonsense() {
        let dir = std::env::temp_dir().join(format!("es-imu-file-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let c = ImuCalib {
            q_ci_wxyz: quat_from_mat(&[[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
            offset_ms: 12.5,
            gyro_bias_rad_s: [0.001, 0.0, -0.002],
            rms_deg: 0.3,
            pairs: 80,
            spread_deg: [6.0, 4.0, 2.0],
            timestamp_source: SOURCE_REALTIME.into(),
            saved_unix_s: Some(1.0),
            mid_exposure_offset_ms: None,
        };
        save_imu_calib(&dir, "0", &c).unwrap();
        save_imu_calib(&dir, "2", &ImuCalib { offset_ms: -4.0, ..c.clone() }).unwrap();
        assert_eq!(load_imu_calib(&dir, "0", SOURCE_REALTIME).unwrap().offset_ms, 12.5);
        assert_eq!(load_imu_calib(&dir, "2", SOURCE_REALTIME).unwrap().offset_ms, -4.0);
        // without a mid-exposure offset the file has the keys it always had, and no more
        let text = fs::read_to_string(dir.join(IMU_CALIB_FILE)).unwrap();
        let keys: Vec<String> = serde_json::from_str::<Value>(&text).unwrap()["cameras"]["0"].as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys, ["gyro_bias_rad_s", "offset_ms", "pairs", "q_ci_wxyz", "rms_deg", "saved_unix_s", "spread_deg", "timestamp_source"]);
        // with one, an older reader still finds `offset_ms`, on sensor timestamps, and ignores the new key
        save_imu_calib(&dir, "2", &ImuCalib { offset_ms: 21.0, mid_exposure_offset_ms: Some(0.5), ..c.clone() }).unwrap();
        let old: Value = serde_json::from_str(&fs::read_to_string(dir.join(IMU_CALIB_FILE)).unwrap()).unwrap();
        assert_eq!((old["cameras"]["2"]["offset_ms"].as_f64(), old["cameras"]["2"]["mid_exposure_offset_ms"].as_f64()), (Some(21.0), Some(0.5)));
        assert_eq!(load_imu_calib(&dir, "2", SOURCE_REALTIME).unwrap().mid_exposure_offset_ms, Some(0.5));
        // a camera mounted 30° off the phone's axes is not a phone camera
        let skew = ImuCalib { q_ci_wxyz: quat_from_mat(&rodrigues([0.0, 0.0, 0.5])), ..c.clone() };
        save_imu_calib(&dir, "0", &skew).unwrap();
        assert!(load_imu_calib(&dir, "0", SOURCE_REALTIME).is_none());
        assert!(load_imu_calib(&dir, "2", SOURCE_REALTIME).is_some());
        assert!(!dir.join(format!("{IMU_CALIB_FILE}.tmp")).exists());
        // a development build's entry of a mid-exposure offset alone is not taken for one on sensor timestamps
        save_imu_calib(&dir, "0", &c).unwrap();
        let mut dev: Value = serde_json::from_str(&fs::read_to_string(dir.join(IMU_CALIB_FILE)).unwrap()).unwrap();
        dev["cameras"]["2"] = serde_json::to_value(ImuCalib { offset_ms: 0.5, ..c.clone() }).unwrap();
        dev["cameras"]["2"]["frame_time"] = json!("mid_exposure");
        fs::write(dir.join(IMU_CALIB_FILE), dev.to_string()).unwrap();
        assert!(load_imu_calib(&dir, "2", SOURCE_REALTIME).is_none());
        assert_eq!(load_imu_calib(&dir, "0", SOURCE_REALTIME).unwrap().offset_ms, 12.5);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The board is seen in the middle of the exposure of the rows it lies
    /// on, not at the sensor timestamp (the start of the first row's). Given
    /// those times the calibration finds no offset where the pipeline adds
    /// none, and translates it into the one on sensor timestamps for the
    /// readers of those; given the sensor timestamps alone it finds the half
    /// exposure and the readout down to the board, on average, and fits worse
    /// for the board's wandering up and down the image.
    #[test]
    fn mid_exposure_times_leave_no_offset_to_find() {
        let (exposure, skew) = (12_000_000i64, 30_000_000i64);
        let solve_with = |mid: bool| -> (ImuCalib, f64) {
            let mut run = Run::new(&format!("mid-{mid}"));
            run.sim.offset_ns = 0.0;
            let mut fracs = Vec::new();
            for _ in 0..2400 {
                let t = run.advance();
                // the board's rows, as a fraction of the frame's height
                let frac = 0.5 + 0.3 * (Sim::secs(t) * 0.7).sin();
                fracs.push(frac);
                let seen = t + exposure / 2 + (skew as f64 * frac) as i64;
                let r = run.sim.board(seen);
                let at = run.imu.frame_time(t, mid.then_some(seen));
                assert_eq!(at, if mid { seen } else { t });
                run.imu.observe(at, Some(&Run::good(r)));
                if run.imu.status().state == ImuState::Calibrated {
                    break;
                }
            }
            let c = run.imu.calibration().unwrap_or_else(|| panic!("mid {mid}: {}", run.imu.message())).clone();
            let saved = load_imu_calib(&run.dir, "0", SOURCE_REALTIME).expect("saved");
            assert_eq!((saved.offset_ms, saved.mid_exposure_offset_ms, saved.pairs), (c.offset_ms, c.mid_exposure_offset_ms, c.pairs));
            (c, fracs.iter().sum::<f64>() / fracs.len() as f64)
        };
        let (mid, _) = solve_with(true);
        let (sensor, frac) = solve_with(false);
        let expect_ms = (exposure / 2) as f64 * 1e-6 + skew as f64 * 1e-6 * frac;
        let mid_ms = mid.mid_exposure_offset_ms.expect("solved on mid-exposure times");
        eprintln!(
            "offset on mid-exposure times {mid_ms:.2} ms (rms {:.3}°, on sensor timestamps {:.2} ms), on sensor timestamps alone {:.2} ms (rms {:.3}°; half exposure + readout to the board {expect_ms:.2} ms)",
            mid.rms_deg, mid.offset_ms, sensor.offset_ms, sensor.rms_deg
        );
        assert!(mid_ms.abs() < 1.0, "{mid_ms} ms left on mid-exposure times");
        assert!((sensor.offset_ms - expect_ms).abs() < 3.0, "{} ms on sensor timestamps", sensor.offset_ms);
        // the translation is what a solve on the sensor timestamps finds
        assert!((mid.offset_ms - expect_ms).abs() < 3.0 && (mid.offset_ms - sensor.offset_ms).abs() < 3.0, "{} ms translated", mid.offset_ms);
        assert_eq!(sensor.mid_exposure_offset_ms, None, "no exposure known, no offset for it");
        assert!(mid.rms_deg <= sensor.rms_deg);
    }

    /// The offset in use (ms, to the µs).
    fn offset_in_use(imu: &Inertial) -> Option<f64> {
        imu.active.map(|a| (a.offset_ns * 1e-3).round() * 1e-3)
    }

    /// A loaded calibration is used on the frame times it has an offset for,
    /// and never put aside for the kind of a frame: one solved on sensor
    /// timestamps alone keeps them for a session whose frames come with their
    /// exposure; one with both offsets takes the sensor's until the first
    /// frame with its exposure, then the mid-exposure one for good. The file
    /// is never written.
    #[test]
    fn a_calibration_is_kept_whatever_the_frames_times() {
        let dir = std::env::temp_dir().join(format!("es-imu-frame-time-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let c = ImuCalib {
            q_ci_wxyz: quat_from_mat(&[[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
            offset_ms: 21.0,
            gyro_bias_rad_s: [0.0; 3],
            rms_deg: 0.3,
            pairs: 80,
            spread_deg: [6.0, 4.0, 2.0],
            timestamp_source: SOURCE_REALTIME.into(),
            saved_unix_s: None,
            mid_exposure_offset_ms: None,
        };
        let fresh = |c: &ImuCalib| {
            save_imu_calib(&dir, "0", c).unwrap();
            let mut imu = Inertial::new();
            imu.configure(&dir, "0", SOURCE_REALTIME, &ImuCfg::default());
            (imu, fs::read(dir.join(IMU_CALIB_FILE)).unwrap())
        };
        // solved on sensor timestamps alone: used on them, whatever the frames say
        let (mut imu, file) = fresh(&c);
        assert_eq!(imu.frame_time(1_000_000, None), 1_000_000);
        assert_eq!(imu.time_kind(), None);
        assert_eq!(imu.frame_time(2_000_000, Some(2_020_000)), 2_000_000);
        assert_eq!(imu.time_kind(), Some(FrameTime::Sensor));
        for i in 3..40 {
            let ts = i * 33_000_000;
            assert_eq!(imu.frame_time(ts, (i % 3 != 0).then_some(ts + 20_000_000)), ts);
            imu.observe(ts, None);
        }
        assert_eq!((imu.calibration(), offset_in_use(&imu)), (Some(&c), Some(21.0)));
        // with both offsets: the sensor's until a frame's exposure is known, then the mid-exposure one
        let both = ImuCalib { mid_exposure_offset_ms: Some(0.4), ..c.clone() };
        let (mut imu, file2) = fresh(&both);
        for i in 0..5 {
            assert_eq!(imu.frame_time(i * 33_000_000, None), i * 33_000_000);
            assert_eq!(offset_in_use(&imu), Some(21.0));
        }
        assert_eq!(imu.frame_time(200_000_000, Some(219_000_000)), 219_000_000);
        assert_eq!((imu.time_kind(), offset_in_use(&imu)), (Some(FrameTime::MidExposure), Some(0.4)));
        // a frame without: the last known time from its timestamp to its board's mid-exposure; the kind holds
        assert_eq!(imu.frame_time(233_000_000, None), 252_000_000);
        assert_eq!(imu.frame_time(266_000_000, Some(281_000_000)), 281_000_000);
        assert_eq!(imu.time_kind(), Some(FrameTime::MidExposure));
        assert_eq!(imu.calibration(), Some(&both));
        assert!(!imu.message().contains("again"), "{}", imu.message());
        // no calibration: the first frame with its exposure decides for the middle of it
        fs::remove_file(dir.join(IMU_CALIB_FILE)).unwrap();
        let mut imu = Inertial::new();
        imu.configure(&dir, "0", SOURCE_REALTIME, &ImuCfg::default());
        assert_eq!(imu.frame_time(1_000_000, None), 1_000_000);
        assert_eq!(imu.frame_time(2_000_000, Some(9_000_000)), 9_000_000);
        assert_eq!(imu.time_kind(), Some(FrameTime::MidExposure));
        // nothing was written over: a file of either kind stays as it was
        save_imu_calib(&dir, "0", &c).unwrap();
        assert_eq!(fs::read(dir.join(IMU_CALIB_FILE)).unwrap(), file);
        save_imu_calib(&dir, "0", &both).unwrap();
        assert_eq!(fs::read(dir.join(IMU_CALIB_FILE)).unwrap(), file2);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Frames of a session whose board is seen `exposure/2 + skew·frac` after
    /// the timestamp; `with_time(i)`: frame `i` comes with that time.
    fn mid_exposure_session(run: &mut Run, frames: usize, with_time: impl Fn(usize) -> bool) -> Vec<Option<f64>> {
        let mut disagreement = Vec::new();
        for i in 0..frames {
            let t = run.advance();
            let frac = 0.5 + 0.3 * (Sim::secs(t) * 0.7).sin();
            let seen = t + 6_000_000 + (30e6 * frac) as i64;
            let r = run.sim.board(seen);
            let at = run.imu.frame_time(t, with_time(i).then_some(seen));
            run.imu.observe(at, Some(&Run::good(r)));
            disagreement.push(run.imu.disagreement_deg());
        }
        disagreement
    }

    /// The phone's first frames can reach the engine before their capture
    /// result, without their exposure, and every later one with it. A
    /// calibration solved on mid-exposure times, loaded, is neither put aside
    /// nor solved again, and agrees with the board once the frames' times are
    /// known.
    #[test]
    fn the_first_frames_without_their_exposure_keep_a_mid_exposure_calibration() {
        let mut run = Run::new("late-result");
        run.sim.offset_ns = 0.0;
        mid_exposure_session(&mut run, 2400, |_| true);
        assert!(run.imu.calibration().is_some(), "{}", run.imu.message());
        // as the file holds it (its numbers read back, to the last digit)
        let solved = load_imu_calib(&run.dir, "0", SOURCE_REALTIME).expect("saved");
        assert!(solved.mid_exposure_offset_ms.is_some_and(|o| o.abs() < 1.0), "{solved:?}");
        let file = fs::read(run.dir.join(IMU_CALIB_FILE)).unwrap();
        // the app starts again: a new session on the saved file
        run.imu = Inertial::new();
        run.imu.configure(&run.dir.clone(), "0", SOURCE_REALTIME, &ImuCfg::default());
        let seen = mid_exposure_session(&mut run, 300, |i| i >= 4);
        assert_eq!(run.imu.time_kind(), Some(FrameTime::MidExposure));
        assert_eq!(run.imu.calibration(), Some(&solved));
        assert!(!run.imu.take_events().calib_saved && run.imu.status().state == ImuState::Calibrated, "{}", run.imu.message());
        assert_eq!(fs::read(run.dir.join(IMU_CALIB_FILE)).unwrap(), file);
        let worst = seen[40..].iter().map(|d| d.expect("checked")).fold(0.0, f64::max);
        assert!(worst < 0.6, "the gyro disagrees with the board by {worst:.2}°");
    }

    /// Frames that come with their exposure and without it in turn: the kind
    /// of time holds, the pairs are kept, and the calibration is solved.
    #[test]
    fn frames_with_and_without_their_exposure_in_turn_still_calibrate() {
        let mut run = Run::new("alternating");
        run.sim.offset_ns = 0.0;
        for i in 0..2400 {
            mid_exposure_session(&mut run, 1, |_| i % 2 == 0);
            if run.imu.status().state == ImuState::Calibrated {
                break;
            }
        }
        let c = run.imu.calibration().unwrap_or_else(|| panic!("{}", run.imu.message()));
        assert!(c.mid_exposure_offset_ms.is_some_and(|o| o.abs() < 1.0), "{c:?}");
    }

    #[test]
    fn the_gyro_gives_the_cameras_angular_velocity() {
        let mut run = Run::new("omega");
        assert!(run.calibrate(1800), "{}", run.imu.message());
        for _ in 0..30 {
            let t = run.advance();
            let r = run.sim.board(t);
            run.imu.observe(t, Some(&Run::good(r)));
        }
        let t = run.advance();
        // the camera's own rate: R_wc(s)ᵀ·dR_wc/ds
        let s = Sim::secs(t);
        let h = 1e-5;
        let truth = scale(q_log(quat_from_mat(&mat_mul(&transpose(&run.sim.r_wc(s - h)), &run.sim.r_wc(s + h)))), 0.5 / h);
        let got = run.imu.angular_velocity(t, 5_000_000).unwrap();
        let err = norm(sub(got, truth)).to_degrees();
        eprintln!("ω {:.1}°/s, off by {err:.3}°/s", norm(truth).to_degrees());
        assert!(err < 0.5, "{err}°/s off");
    }

    #[test]
    fn recording_follows_the_session() {
        let mut run = Run::new("session-rec");
        let session = run.dir.join("session");
        fs::create_dir_all(&session).unwrap();
        run.imu.start_recording(&session);
        for _ in 0..30 {
            let t = run.advance();
            run.imu.observe(t, None);
        }
        run.imu.stop_recording(true);
        let (head, recs) = imu_record::read(&session.join(imu_record::IMU_FILE)).unwrap();
        assert_eq!(head["camera_timestamp_source"], SOURCE_REALTIME);
        // the header's keys as a recording's IMU files have them
        assert_eq!((head["schema"].as_str(), head["clock"].as_str()), (Some(imu_record::SCHEMA), Some("boottime")));
        assert_eq!(head["requested_hz"], 200);
        for kind in [1, 2] {
            let t: Vec<i64> = recs.iter().filter(|r| r.kind == kind).map(|r| r.t_ns).collect();
            assert!(t.len() > 150 && t.windows(2).all(|w| w[0] < w[1]), "each kind in time order");
        }

        // a session that caught nothing keeps no IMU file either
        let empty = run.dir.join("empty");
        fs::create_dir_all(&empty).unwrap();
        run.imu.start_recording(&empty);
        let t = run.advance();
        run.imu.observe(t, None);
        run.imu.stop_recording(false);
        assert!(fs::read_dir(&empty).unwrap().next().is_none());
    }
}
