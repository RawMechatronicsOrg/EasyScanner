//! Two phones on one mount (docs/TWO_PHONES.md): where the one's camera is in
//! the other's, and what follows from that for their poses. The rig's pose is
//! that of phone a's camera.

use std::path::Path;

use scan_algo::geom::{M3, Pose, V3, add, mat_mul, mat_t_vec, mat_vec, scale, sub, transpose};
use serde::Deserialize;

pub const PAIR_JSON: &str = "pair.json";
pub const PAIR_SCHEMA: &str = "easyscanner.pair.v1";

/// Phone a and phone b, as indices.
pub const A: usize = 0;
pub const B: usize = 1;
/// Their names in the files.
pub const EYES: [&str; 2] = ["a", "b"];

/// `pair.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct Rig {
    schema: String,
    b_in_a: Placed,
    #[serde(default)]
    pub sure: Sure,
    pub laser: Option<Plane>,
    pub a: Option<Lens>,
    pub b: Option<Lens>,
}

/// `x_a = r · x_b + t_mm`.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Placed {
    r: M3,
    t_mm: V3,
}

/// How well it is known, 1 sigma.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct Sure {
    pub turn_deg: f64,
    pub shift_mm: f64,
}

/// The plane of light, `n · x = d` in a's camera frame, mm.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Plane {
    pub n: V3,
    pub d: f64,
    pub rms_mm: Option<f64>,
}

/// Whose calibration it is.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Lens {
    pub width: f64,
    pub height: f64,
    pub fx: f64,
}

impl Rig {
    pub fn read(path: &Path) -> Result<Rig, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let r: Rig = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if r.schema != PAIR_SCHEMA {
            return Err(format!("{}: schema {:?}, not {PAIR_SCHEMA}", path.display(), r.schema));
        }
        Ok(r)
    }

    /// A point of an eye's camera frame in a's.
    pub fn in_a(&self, eye: usize, x: V3) -> V3 {
        if eye == A { x } else { add(mat_vec(&self.b_in_a.r, x), self.b_in_a.t_mm) }
    }

    /// A point of a's camera frame in an eye's.
    pub fn in_eye(&self, eye: usize, x: V3) -> V3 {
        if eye == A { x } else { mat_t_vec(&self.b_in_a.r, sub(x, self.b_in_a.t_mm)) }
    }

    /// The rig's pose (board to a's camera) from that of an eye's camera.
    pub fn rig_of(&self, eye: usize, p: &Pose) -> Pose {
        if eye == A {
            return *p;
        }
        Pose { r: mat_mul(&self.b_in_a.r, &p.r), t: self.in_a(B, p.t) }
    }

    /// The pose of an eye's camera from the rig's.
    pub fn eye_of(&self, eye: usize, rig: &Pose) -> Pose {
        if eye == A {
            return *rig;
        }
        let back = transpose(&self.b_in_a.r);
        Pose { r: mat_mul(&back, &rig.r), t: self.in_eye(B, rig.t) }
    }

    /// Between the two cameras, mm.
    pub fn baseline_mm(&self) -> f64 {
        scan_algo::geom::norm(self.b_in_a.t_mm)
    }

    /// Where b's camera is, in a's frame, mm.
    pub fn b_at(&self) -> V3 {
        scale(self.b_in_a.t_mm, 1.0)
    }
}
