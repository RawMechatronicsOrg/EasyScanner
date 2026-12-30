//! Two phones on one mount (docs/TWO_PHONES.md): where the one's camera is in
//! the other's, and what follows from that for their poses. The rig's pose is
//! that of phone a's camera.
//!
//! **One pose from two.** Each phone tells where the board is to its own
//! camera. Carried over by the mount both are poses of a's camera, and the
//! board lies a little elsewhere by the one than by the other: a small turn
//! about the place that is scanned and a small shift of it. That difference is
//! what is shared out, and not the cameras' places and turns apart from each
//! other: a turn that is wrong by 0.1 deg comes with a camera that is wrong by
//! half a millimetre the other way, and the object stays where it is; averaged
//! one by one with weights of their own they would move it. The mount's own
//! error has that lever for good, and counts for b by the distance.
//!
//! **What a phone's pose is worth.** The board's expected error is reckoned
//! from its corners and holds, but for what they share (the lens, the paper).
//! The map's is the tracker's own, and that is a third to a fifth of the truth
//! ([`Told::off_mm`]). A picture tells what is across the line of sight better
//! than what is along it, and the two phones look from two sides: so each
//! pose counts most where its own camera sees best ([`knows`]).

use std::collections::VecDeque;
use std::path::Path;

use easyscanner_engine::h;
use easyscanner_track::geom::log;
use easyscanner_track::mat::{self, M};
use easyscanner_track::tracker::How;
use scan_algo::geom::{Intrinsics, M3, Pose, V3, add, cross, mat_from_quat, mat_mul, mat_t_vec, mat_vec, norm, normalize, quat_from_mat, rotation_distance, scale, sub, transpose};
use serde::Deserialize;

use crate::adjust::moved;
use crate::refine::pose_of;

pub const PAIR_JSON: &str = "pair.json";
pub const PAIR_SCHEMA: &str = "easyscanner.pair.v1";

/// Phone a and phone b, as indices.
pub const A: usize = 0;
pub const B: usize = 1;
/// Their names in the files.
pub const EYES: [&str; 2] = ["a", "b"];

/// Cameras nearer to each other than this, mm, are no pair.
const LEAST_BASE_MM: f64 = 20.0;
/// What the board's corners share, and the points of a map, is in no reckoning of theirs, mm. By the finished surface the poses of the
/// board were 0.4 mm off on the strobed films, 0.3 of it their noise, and those of the map 0.24 to 0.63 (research/boardless/README.md).
const BOARD_SHARED_MM: f64 = 0.2;
const MAP_SHARED_MM: f64 = 0.4;
/// The tracker's own figure is a third to a fifth of the error.
const MAP_OWN: f64 = 4.0;
/// What [`crate::boardless`] has added to it in the result.
const MAP_ADDED_MM: f64 = 0.6;
/// A pose that says nothing of its error, mm.
const UNSAID_MM: f64 = 1.0;
/// A camera knows its pose by what it sees so far about the place that is scanned, mm: across the board, and up from it.
const SEEN_MM: [f64; 3] = [100.0, 100.0, 30.0];
/// Two poses further apart than this many sigmas of both are not of one moment: one of them is wrong.
const APART: f64 = 3.0;
/// The rig's way is told from its last poses no older than this, ns.
pub const WAY_NS: i64 = 250_000_000;
/// The next pose is expected by them and the gyroscope: its turn so well, deg (the last pose's own error and the gyroscope's), its
/// place by how a hand speeds up, mm/s2, or how fast it goes where no speed is known yet, mm/s; and never better than this, mm.
const WAY_DEG: f64 = 0.12;
const HAND_MM_S2: f64 = 900.0;
const HAND_MM_S: f64 = 150.0;
const WAY_MM: f64 = 0.7;
/// Of two poses the one so near to what a witness says, in its sigmas, and the other so many times farther off, is the right one.
const NEAR: f64 = 2.5;
const FARTHER: f64 = 2.0;
/// A pose nobody else has a word on is not the rig's so many sigmas from where its way leads.
pub const LEAPS: f64 = 5.0;

/// `pair.json`.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "File")]
pub struct Rig {
    /// `x_a = b_in_a.to_cam(x_b)`.
    b_in_a: Pose,
    pub sure: Sure,
    /// Its normal is of length 1.
    pub laser: Option<Plane>,
    pub a: Option<Lens>,
    pub b: Option<Lens>,
}

#[derive(Deserialize)]
struct File {
    schema: String,
    b_in_a: Placed,
    #[serde(default)]
    sure: Sure,
    laser: Option<Plane>,
    a: Option<Lens>,
    b: Option<Lens>,
}

/// `x_a = r · x_b + t_mm`.
#[derive(Deserialize)]
struct Placed {
    r: M3,
    t_mm: V3,
}

/// How well it is known, 1 sigma.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Sure {
    pub turn_deg: f64,
    pub shift_mm: f64,
}

impl Default for Sure {
    /// A calibration that does not say.
    fn default() -> Sure {
        Sure { turn_deg: 0.03, shift_mm: 0.1 }
    }
}

/// The plane of light, `n · x = d` in a's camera frame, mm.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Plane {
    pub n: V3,
    pub d: f64,
    pub rms_mm: Option<f64>,
    /// How far apart the two cameras' own fits of it were.
    pub apart_deg: Option<f64>,
    pub apart_mm: Option<f64>,
}

/// Whose calibration it is.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Lens {
    pub width: f64,
    pub height: f64,
    pub fx: f64,
}

impl TryFrom<File> for Rig {
    type Error = String;

    fn try_from(f: File) -> Result<Rig, String> {
        if f.schema != PAIR_SCHEMA {
            return Err(format!("schema {:?}, not {PAIR_SCHEMA}", f.schema));
        }
        let (r, t) = (f.b_in_a.r, f.b_in_a.t_mm);
        // rounded in the file, a rotation again; what is none by more than rounding is a mistake
        let turn = mat_from_quat(quat_from_mat(&r));
        let off = r.iter().flatten().zip(turn.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        if off.is_nan() || off > 1e-3 {
            return Err("b_in_a.r is no rotation".into());
        }
        if !(LEAST_BASE_MM..1e4).contains(&norm(t)) {
            return Err(format!("the cameras are {:.1} mm apart by b_in_a.t_mm", norm(t)));
        }
        if !(f.sure.turn_deg >= 0.0 && f.sure.shift_mm >= 0.0) {
            return Err("sure is less than nothing".into());
        }
        let laser = match f.laser {
            None => None,
            Some(p) => {
                let n = normalize(p.n).filter(|n| n.iter().chain([&p.d]).all(|v| v.is_finite())).ok_or("laser.n has no direction")?;
                Some(Plane { n, d: p.d / norm(p.n), ..p })
            }
        };
        Ok(Rig { b_in_a: Pose { r: turn, t }, sure: f.sure, laser, a: f.a, b: f.b })
    }
}

impl Rig {
    pub fn read(path: &Path) -> Result<Rig, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Whether it was made with the lens an eye has now: `k`.
    pub fn fits(&self, eye: usize, k: &Intrinsics) -> bool {
        [self.a, self.b][eye].is_none_or(|l| l.width == k.width && l.height == k.height && (l.fx - k.fx).abs() <= 0.002 * k.fx)
    }

    /// Between the two lenses, mm.
    pub fn baseline_mm(&self) -> f64 {
        norm(self.b_in_a.t)
    }

    /// `x_a = b_in_a().to_cam(x_b)`.
    pub fn b_in_a(&self) -> &Pose {
        &self.b_in_a
    }

    /// The rig's pose (board to a's camera) from that of an eye's camera.
    pub fn rig_of(&self, eye: usize, p: &Pose) -> Pose {
        if eye == A {
            return *p;
        }
        Pose { r: mat_mul(&self.b_in_a.r, &p.r), t: self.b_in_a.to_cam(p.t) }
    }

    /// The pose of an eye's camera from the rig's.
    pub fn eye_of(&self, eye: usize, rig: &Pose) -> Pose {
        if eye == A {
            return *rig;
        }
        seen_from(&self.b_in_a, rig)
    }

    /// The plane of light in an eye's camera frame, when the calibration holds it.
    pub fn plane_of(&self, eye: usize) -> Option<(V3, f64)> {
        let p = self.laser?;
        Some(if eye == A { (p.n, p.d) } else { carried(&self.b_in_a, (p.n, p.d)) })
    }

    /// How far the mount may put something this far from the cameras, mm.
    pub fn off_mm(&self, far_mm: f64) -> f64 {
        self.sure.shift_mm.hypot(self.sure.turn_deg.to_radians() * far_mm)
    }

    /// One pose from what the phones told, `at` (the board's frame) being what is scanned. Where they are too far apart to be both
    /// right, `which` says whose it is.
    pub fn fuse(&self, told: [Option<Told>; 2], at: V3, which: impl FnOnce([&Pose; 2]) -> Option<usize>) -> Fused {
        let [a, b] = [A, B].map(|i| told[i].map(|t| self.rig_of(i, &t.pose)));
        let off = |i: usize| told[i].map(|t| if i == A { t.off_mm() } else { t.off_mm().hypot(self.off_mm(norm(t.pose.to_cam(at)))) });
        let (Some(pa), Some(pb), Some(oa), Some(ob)) = (a, b, off(A), off(B)) else {
            let one = |i: usize, p: Option<Pose>| Some(One { pose: p?, off_mm: off(i)?, by: By::One(i) });
            return Fused { one: one(A, a).or_else(|| one(B, b)), apart: None };
        };
        let (w, v) = between(&pa, &pb, at);
        let own = |i: usize, off: f64| told[i].and_then(|t| knows(&t.pose, at, off));
        // whose it is where both cannot be right
        let of_one = |apart: Apart, which: Option<usize>| Fused { one: which.map(|i| One { pose: [pa, pb][i], off_mm: [oa, ob][i], by: By::One(i) }), apart: Some(apart) };
        let (Some(ka), Some(kb)) = (own(A, oa), own(B, ob)) else {
            // by one of them what is scanned is behind its camera. `at` is one phone's word, so that alone does not say whose fault it is
            return of_one(Apart { mm: norm(v), deg: norm(w).to_degrees(), most: f64::INFINITY }, which([&pa, &pb]));
        };
        let loose = |i: &M<6, 6>| -> [f64; 2] {
            let c = mat::inv(i);
            [0, 3].map(|k| (c[k][k] + c[k + 1][k + 1] + c[k + 2][k + 2]).sqrt())
        };
        let (la, lb) = (loose(&ka), loose(&kb));
        let apart = Apart { mm: norm(v), deg: norm(w).to_degrees(), most: (norm(w) / la[0].hypot(lb[0])).max(norm(v) / la[1].hypot(lb[1])) / APART };
        if apart.most > 1.0 {
            return of_one(apart, which([&pa, &pb]));
        }
        let all = mat::add(&ka, &kb);
        let one = mat::solve_vec(&all, &mat::vec_mul(&kb, &[w[0], w[1], w[2], v[0], v[1], v[2]]))
            .map(|d| One { pose: moved(&pa, [d[0], d[1], d[2]], [d[3], d[4], d[5]], at), off_mm: loose(&all)[1], by: By::Both });
        Fused { one, apart: Some(apart) }
    }
}

/// The pose of a camera that sits at `at` in the one `p` is of (`x_p = at.to_cam(x)`).
pub fn seen_from(at: &Pose, p: &Pose) -> Pose {
    Pose { r: mat_mul(&transpose(&at.r), &p.r), t: at.to_board(p.t) }
}

/// A plane of the frame `at` leads to, in the frame it leads from.
pub fn carried(at: &Pose, (n, d): (V3, f64)) -> (V3, f64) {
    (mat_t_vec(&at.r, n), d - scan_algo::geom::dot(n, at.t))
}

/// The turn (rad, about `at`) and the shift (mm) of the board that make `b` of the pose `a`, as [`moved`] takes them.
pub fn between(a: &Pose, b: &Pose, at: V3) -> (V3, V3) {
    let turn = mat_mul(&transpose(&b.r), &a.r);
    (log(&turn), sub(sub(b.camera_position(), at), mat_vec(&turn, sub(a.camera_position(), at))))
}

/// What a camera at `p` knows of the board's turn about `at` and of its shift (the inverse of their covariance, 1/rad2 and 1/mm2)
/// by points about `at`, when it puts what is there `off` mm off: tight across its line of sight, loose along it.
fn knows(p: &Pose, at: V3, off: f64) -> Option<M<6, 6>> {
    let mut a = [[0.0; 6]; 6];
    for i in 0..8 {
        let lever = [0, 1, 2].map(|k| if i >> k & 1 == 0 { SEEN_MM[k] } else { -SEEN_MM[k] });
        let c = p.to_cam(add(at, lever));
        if c[2] <= 1.0 {
            return None;
        }
        for axis in 0..2 {
            let mut g = [0.0; 3];
            (g[axis], g[2]) = (1.0 / c[2], -c[axis] / (c[2] * c[2]));
            let g = mat_t_vec(&p.r, g);
            let t = cross(lever, g);
            let j = [t[0], t[1], t[2], g[0], g[1], g[2]];
            for (row, x) in a.iter_mut().zip(j) {
                row.iter_mut().zip(j).for_each(|(o, y)| *o += x * y);
            }
        }
    }
    let c = mat::solve(&a, &mat::eye())?;
    Some(mat::scaled(&a, (c[3][3] + c[4][4] + c[5][5]) / (off * off)))
}

/// A phone's pose as its engine and tracker told it.
#[derive(Clone, Copy, Debug)]
pub struct Told {
    /// Of its own camera.
    pub pose: Pose,
    /// The error the result says it has, mm.
    pub sigma_mm: f64,
    /// By the board, or by the map.
    pub how: How,
}

impl Told {
    /// From a result's header; `None` without a pose.
    pub fn of(head: &[f32]) -> Option<Told> {
        (head.len() >= h::LEN && head[h::DETECTED] == 1.0).then(|| Told {
            pose: pose_of(head),
            sigma_mm: head[h::POSE_SIGMA_MM] as f64,
            how: if head[h::POSE_FROM_MARKERS] == 1.0 { How::Map } else { How::Board },
        })
    }

    /// How far the pose may put the object from where it is, mm, 1 sigma: what it says of itself in one measure for both kinds.
    pub fn off_mm(&self) -> f64 {
        if !self.sigma_mm.is_finite() {
            return UNSAID_MM;
        }
        match self.how {
            How::Board => BOARD_SHARED_MM.hypot(self.sigma_mm),
            _ => MAP_SHARED_MM.hypot(MAP_OWN * (self.sigma_mm.powi(2) - MAP_ADDED_MM.powi(2)).max(0.0).sqrt()),
        }
    }
}

/// Whose pose it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    Both,
    One(usize),
}

impl By {
    pub fn name(self) -> &'static str {
        match self {
            By::Both => "ab",
            By::One(i) => EYES[i],
        }
    }
}

/// How far b's pose, carried over, is from a's.
#[derive(Clone, Copy, Debug)]
pub struct Apart {
    /// At what is scanned.
    pub mm: f64,
    pub deg: f64,
    /// 1: as far as both may be off. More: one of them is wrong.
    pub most: f64,
}

/// A pose of the rig.
#[derive(Clone, Copy, Debug)]
pub struct One {
    pub pose: Pose,
    pub off_mm: f64,
    pub by: By,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Fused {
    /// `None` where no phone has one, or where they contradict each other and nothing tells who is right.
    pub one: Option<One>,
    pub apart: Option<Apart>,
}

/// Which of two is right by how far each is from what a witness says, in the witness's sigmas; `None` where that does not tell.
pub fn nearer([a, b]: [f64; 2]) -> Option<usize> {
    let (near, far, i) = if a <= b { (a, b, A) } else { (b, a, B) };
    (near < NEAR && far > NEAR && far > FARTHER * near).then_some(i)
}

/// The rig's last poses: a witness of the next one, with the gyroscope.
#[derive(Default)]
pub struct Way {
    last: VecDeque<(i64, Pose)>,
}

impl Way {
    pub fn push(&mut self, t_ns: i64, p: Pose) {
        self.last.retain(|l| (1..WAY_NS).contains(&(t_ns - l.0)));
        self.last.push_back((t_ns, p));
    }

    pub fn clear(&mut self) {
        self.last.clear();
    }

    /// When the last of them was.
    pub fn since(&self) -> Option<i64> {
        self.last.back().map(|l| l.0)
    }

    /// How far each of two poses at `t_ns` is from where the way so far leads, in sigmas. `turn`: the camera's since the last of
    /// them, by the gyroscope (its vectors now to its vectors then).
    pub fn off(&self, t_ns: i64, turn: Option<&M3>, at: V3, p: [&Pose; 2]) -> Option<[f64; 2]> {
        let ((t1, last), turn) = (self.last.back()?, turn?);
        let dt = (t_ns - t1) as f64 * 1e-9;
        if !(0.0..WAY_NS as f64 * 1e-9).contains(&dt) || dt == 0.0 {
            return None;
        }
        let (c1, before) = (last.camera_position(), self.last.iter().rev().nth(1));
        let (c, off) = match before {
            Some((t0, q)) => {
                let past = (t1 - t0) as f64 * 1e-9;
                // the speed is as wrong as the two poses it is told by, the more so the nearer they are in time: those of two phones
                // that each go by themselves are a few ms apart
                let speed = std::f64::consts::SQRT_2 * WAY_MM / past;
                (add(c1, scale(sub(c1, q.camera_position()), dt / past)), (0.5 * HAND_MM_S2 * dt * (dt + past)).hypot(speed * dt))
            }
            None => (c1, HAND_MM_S * dt),
        };
        let r = mat_mul(&transpose(turn), &last.r);
        let next = Pose { r, t: scale(mat_vec(&r, c), -1.0) };
        let far = norm(last.to_cam(at));
        // a turn that is off moves what is there by the lever, and the place that is off comes on top
        let mm = WAY_MM.hypot(off).hypot(WAY_DEG.to_radians() * far);
        Some(p.map(|p| {
            let turned = rotation_distance(&next.r, &p.r).to_degrees() / WAY_DEG;
            turned.max(norm(between(&next, p, at).1) / mm)
        }))
    }
}

#[cfg(test)]
#[path = "rig_scene.rs"]
pub(crate) mod scene;

#[cfg(test)]
#[path = "rig_tests.rs"]
mod tests;
