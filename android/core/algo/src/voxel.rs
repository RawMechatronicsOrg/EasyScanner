//! Voxel consensus behind the scan cloud: a point only counts once
//! independent observations agree on where the surface is.
//!
//! The board pose jitters, and now and then a frame is simply wrong; every
//! stripe point it triangulates lands where the pose says, so a bad frame
//! writes a ghost stripe into the cloud. One frame cannot tell its own pose
//! error, but two looks at the same spot from different places can: their
//! errors are independent, so where they agree the surface is real. The
//! board frame is cut into cubes of [`VoxelCfg::size_mm`]; each voxel keeps
//! what it has been told — how many points, from how many frames, from which
//! viewpoints, and how thick the points lie — and is **confirmed** once
//!
//! - at least [`VoxelCfg::min_frames`] distinct frames and
//!   [`VoxelCfg::min_points`] points fell in it,
//! - from at least [`VoxelCfg::min_views`] distinct viewpoints (camera
//!   centres seen from the voxel at least [`VoxelCfg::view_angle_deg`]
//!   apart), each with at least [`VoxelCfg::min_view_points`] points of its own,
//! - and its points lie within [`VoxelCfg::max_thickness_mm`] RMS of their
//!   best-fit plane.
//!
//! Agreement is thus checked twice: coarsely by co-occupancy (the views'
//! points fall into one voxel) and finely by the thickness (they form one
//! layer, not two). The fine check needs the voxel's points to spread over
//! it: two stripes that cross a voxel side by side cannot tell a steep
//! surface from two disagreeing layers, so there only co-occupancy holds and
//! the voxel size is the tolerance.
//!
//! Only points of confirmed voxels leave the engine (see `cloud`). Density
//! here means confirmation, not point count: a slow pass from one place puts
//! hundreds of points in a voxel and still gives one viewpoint, so it stays
//! pending however long it dwells.
//!
//! Agreement is not everything: a reflection, or a pose that was wrong the
//! same way twice, can be confirmed too. But a ghost stands where nothing is,
//! and the camera then sees a surface **through** it. A voxel a ray passes on
//! its way to a confirmed surface, from three places, is carved away
//! ([`VoxelGrid::carve`]); points that fall there later start it over.
//!
//! Display levels, for the live preview: 0 pending (one viewpoint, too
//! little evidence, or the observations disagree), 1 confirmed
//! (`min_views` viewpoints), 2 one viewpoint more, 3 two or more viewpoints
//! more — strongly confirmed. Levels 1–3 are exported.

use std::collections::HashMap;
use std::mem::size_of;

use serde::Deserialize;

use crate::geom::{Pose, V3, norm, normalize, sub};

/// Distinct viewpoints a voxel remembers: enough to tell level 3 (two more
/// than the default `min_views`). Observations from a further direction
/// join the nearest one.
pub const MAX_VIEWS: usize = 4;
/// Display levels, 0 (pending) to 3 (strongly confirmed).
pub const LEVELS: usize = 4;

/// The consensus rule (config section `voxel`). The defaults are chosen for
/// a phone at 150–500 mm from a small object on an A4–A2 board, with the
/// 0.35 mm per-point scatter a real phone showed (the laser-plane fit rms).
#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct VoxelCfg {
    /// Voxel edge, mm. The size has two jobs. It is the tolerance of
    /// co-occupancy, the most a point can be off and still be confirmed by
    /// correct ones it shares a voxel with. And the voxel must hold enough
    /// surface for the thickness test to mean anything: the in-plane spread
    /// of a covered voxel (size/√12) has to stand well above the point
    /// scatter and [`VoxelCfg::max_thickness_mm`], or a blob of two
    /// disagreeing layers fits a plane as well as a noisy surface does. At
    /// 2 mm that spread is 0.58 mm, too close to the 0.35 mm scatter to tell
    /// the two apart; at 3 mm it is 0.87 mm, so layers about 1 mm apart are
    /// caught while a 90° edge through a voxel stays thin enough (0.46 mm
    /// with the scatter) and a 5 mm radius bends only 0.2 mm across it. At
    /// the 0.3–1 mm a pixel spans 150–500 mm away, one stripe crossing a
    /// voxel puts 3–10 points in it. Exports keep the raw points, so the
    /// size is no limit on detail. A new size takes effect when the grid is
    /// empty (the next clear): voxels already filled cannot be re-cut.
    pub size_mm: f64,
    /// Distinct frames. Two stripes through a voxel are two straight
    /// segments, and two parallel segments always lie in one plane: an
    /// offset between them is invisible to the thickness test. A third makes
    /// the test meaningful.
    pub min_frames: u32,
    /// Points. Three points always fit a plane exactly, so their thickness
    /// says nothing; 8 ≈ `min_frames` x the 3 points one crossing gives at
    /// the coarsest resolution (640 px wide at 500 mm, ~1 mm a pixel).
    pub min_points: u32,
    /// Distinct viewpoints for level 1 (confirmed, exported). One viewpoint,
    /// however long it dwells, repeats the same pose error and the same
    /// triangulation geometry; a second one is the cheapest independent
    /// check. Clamped to 1..=[`MAX_VIEWS`]; 1 confirms on agreement across
    /// frames alone.
    pub min_views: u32,
    /// Points a viewpoint must put into the voxel to count: a stray crossing
    /// from one odd pose (1–2 points) cannot stand in for an independent
    /// pass, while a real pass crossing a 3 mm voxel delivers 3–10 points per
    /// frame.
    pub min_view_points: u32,
    /// Two observations are distinct viewpoints when the directions from the
    /// point to their camera centres differ by this much: the camera moved
    /// at least 21 mm sideways at 150 mm, 42 mm at 300 mm, 70 mm at 500 mm.
    /// A sweep crosses a voxel within tens of milliseconds, and a wrist turn
    /// sweeps the stripe without moving the camera centre, so neither reaches
    /// it; walking a few centimetres around the object does. An angle rather
    /// than a baseline, because the angle is what decorrelates both the board
    /// pose (the board seen from elsewhere) and the triangulation (another
    /// ray through the point); moving straight in or out changes little of
    /// either.
    pub view_angle_deg: f64,
    /// RMS distance of the voxel's points from their best-fit plane (its
    /// "thickness"), mm. A consistently measured surface is as thin as the
    /// point scatter, ~0.35 mm; 0.6 (1.7x that) leaves room for grazing
    /// views, curvature and each viewpoint's own triangulation bias, and
    /// stays below the 0.87 mm in-plane spread of a 3 mm voxel. With that
    /// scatter, two equal layers 1 mm apart, or a fifth of the points 1.25 mm
    /// off the rest, make a voxel thicker: a conflict, shown pending and not
    /// exported until agreeing observations outweigh the stray ones.
    pub max_thickness_mm: f64,
    /// Memory bound: a voxel takes 88 bytes plus ~20 of hash map, ~55 MB at
    /// the cap. At 3 mm the surface of a 200 mm object is ~11 k voxels; the
    /// cap is 45 times that and is reached only by stray points. A full grid
    /// refuses points in new voxels (the cloud reports full) while the
    /// existing ones keep collecting.
    pub max_voxels: usize,
}

impl Default for VoxelCfg {
    fn default() -> Self {
        VoxelCfg {
            size_mm: 3.0,
            min_frames: 3,
            min_points: 8,
            min_views: 2,
            min_view_points: 3,
            view_angle_deg: 8.0,
            max_thickness_mm: 0.6,
            max_voxels: 500_000,
        }
    }
}

#[cfg(test)]
impl VoxelCfg {
    /// Every point confirmed at once: for tests of the export format, not
    /// of the consensus.
    pub(crate) fn every_point() -> Self {
        VoxelCfg { min_frames: 1, min_points: 1, min_views: 1, min_view_points: 1, ..VoxelCfg::default() }
    }
}

/// The voxel edge actually used: positive and bounded, whatever was sent.
fn sane_size(mm: f64) -> f64 {
    mm.max(0.1).min(50.0) // max/min, not clamp: a NaN becomes 0.1
}

// Voxel states. 1..=3 are the confirmed levels.
const PENDING: u8 = 0;
const CONFLICT: u8 = 4;
/// Seen through: not exported, not shown, and no longer in the map.
const CARVED: u8 = 5;
const STATES: usize = 6;

/// Places (camera centres) a voxel must be seen through from …
const CARVE_VIEWS: usize = 3;
/// … each this far from the others (mm). The iOS app's numbers.
const CARVE_BASELINE_MM: f64 = 20.0;
/// How close to the ray a voxel's points must lie (mm).
const CARVE_LATERAL_MM: f64 = 0.8;
/// Neighbouring stripe points further apart than this are the two sides of
/// an edge, where a ray may have grazed what it seems to pass through (mm).
const CARVE_GAP_MM: f64 = 4.0;
/// The cell (normalised image units) the hits are looked up by; the lateral
/// distance must fit into one from the nearest working range (120 mm) on.
const CARVE_CELL: f64 = 0.008;

/// Display level of a state: a conflict shows as pending.
#[inline]
fn level_of(state: u8) -> u8 {
    if state >= CONFLICT { 0 } else { state }
}

/// Unit vectors are stored as i16 x this (0.002° resolution).
const DIR_SCALE: f32 = i16::MAX as f32;

#[derive(Clone, Copy, Default)]
struct View {
    /// Unit direction from the point to the camera centre, x [`DIR_SCALE`].
    dir: [i16; 3],
    points: u16,
}

impl View {
    fn cos_to(&self, d: [f32; 3]) -> f32 {
        (self.dir[0] as f32 * d[0] + self.dir[1] as f32 * d[1] + self.dir[2] as f32 * d[2]) / DIR_SCALE
    }
}

/// What one voxel was told. Positions are relative to the voxel's corner
/// (`key · size`), where f32 keeps 0.1 µm resolution however far from the
/// board origin the voxel is.
#[derive(Clone)]
struct Voxel {
    key: [i16; 3],
    state: u8,
    n_views: u8,
    points: u32,
    frames: u32,
    last_frame: u32,
    /// Welford mean and co-moments `[xx, xy, xz, yy, yz, zz]` of the points.
    mean: [f32; 3],
    m2: [f32; 6],
    /// The first `n_views` are pairwise at least the view angle apart (the
    /// first observation from a new direction anchors it), so `n_views` is a
    /// lower bound on the distinct viewpoints seen.
    views: [View; MAX_VIEWS],
}

impl Voxel {
    fn new(key: [i16; 3]) -> Self {
        Voxel {
            key,
            state: PENDING,
            n_views: 0,
            points: 0,
            frames: 0,
            last_frame: 0,
            mean: [0.0; 3],
            m2: [0.0; 6],
            views: [View::default(); MAX_VIEWS],
        }
    }

    /// Take one point `q` (voxel-local) seen in `frame` from direction `dir`.
    fn observe(&mut self, q: [f32; 3], frame: u32, dir: [f32; 3], cos_view: f32) {
        if self.points == 0 || frame != self.last_frame {
            // frames arrive in order, so a change of frame is a new frame
            self.frames += 1;
            self.last_frame = frame;
        }
        self.points += 1;
        let n = self.points as f32;
        let d = [q[0] - self.mean[0], q[1] - self.mean[1], q[2] - self.mean[2]];
        for (m, di) in self.mean.iter_mut().zip(d) {
            *m += di / n;
        }
        let e = [q[0] - self.mean[0], q[1] - self.mean[1], q[2] - self.mean[2]];
        let m2 = &mut self.m2;
        m2[0] += d[0] * e[0];
        m2[1] += d[0] * e[1];
        m2[2] += d[0] * e[2];
        m2[3] += d[1] * e[1];
        m2[4] += d[1] * e[2];
        m2[5] += d[2] * e[2];

        let nv = self.n_views as usize;
        let views = &mut self.views;
        let slot = match (0..nv).find(|&i| views[i].cos_to(dir) >= cos_view) {
            Some(i) => i,
            None if nv < MAX_VIEWS => {
                views[nv].dir = dir.map(|c| (c * DIR_SCALE).round() as i16);
                self.n_views += 1;
                nv
            }
            // all slots taken: the new direction joins the nearest
            None => (0..nv).max_by(|&a, &b| views[a].cos_to(dir).total_cmp(&views[b].cos_to(dir))).unwrap_or(0),
        };
        views[slot].points = views[slot].points.saturating_add(1);
    }

    /// Mean squared distance of the points from their best-fit plane: the
    /// smallest eigenvalue of their covariance.
    fn thickness_sq(&self) -> f64 {
        if self.points == 0 {
            return 0.0;
        }
        let n = self.points as f64;
        smallest_eigenvalue(self.m2.map(|v| v as f64 / n)).max(0.0)
    }

    /// The state the evidence so far earns under `cfg`.
    fn judge(&self, cfg: &VoxelCfg) -> u8 {
        let views = self.views[..self.n_views as usize].iter().filter(|v| v.points as u32 >= cfg.min_view_points).count() as u32;
        let min_views = cfg.min_views.clamp(1, MAX_VIEWS as u32);
        if self.frames < cfg.min_frames || self.points < cfg.min_points || views < min_views {
            return PENDING;
        }
        if self.thickness_sq() > cfg.max_thickness_mm * cfg.max_thickness_mm {
            return CONFLICT;
        }
        1 + (views - min_views).min(2) as u8
    }
}

/// Smallest eigenvalue of the symmetric 3x3 `[xx, xy, xz, yy, yz, zz]` in
/// closed form (the trigonometric solution of the characteristic cubic):
/// it runs for every point pushed, where a Jacobi sweep would cost ten times
/// as much.
fn smallest_eigenvalue(c: [f64; 6]) -> f64 {
    let [a, b, cc, d, e, f] = c;
    let p1 = b * b + cc * cc + e * e;
    if p1 == 0.0 {
        return a.min(d).min(f);
    }
    let q = (a + d + f) / 3.0;
    let p2 = (a - q).powi(2) + (d - q).powi(2) + (f - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    // B = (A − qI) / p; its determinant fixes the angle of the roots
    let (ba, bd, bf, bb, bc, be) = ((a - q) / p, (d - q) / p, (f - q) / p, b / p, cc / p, e / p);
    let det = ba * (bd * bf - be * be) - bb * (bb * bf - be * bc) + bc * (bb * be - bd * bc);
    let phi = (0.5 * det).clamp(-1.0, 1.0).acos() / 3.0;
    q + 2.0 * p * (phi + 2.0 * std::f64::consts::FRAC_PI_3).cos()
}

/// The map's key of a voxel.
fn pack(key: [i16; 3]) -> u64 {
    ((key[0] as u16 as u64) << 32) | ((key[1] as u16 as u64) << 16) | key[2] as u16 as u64
}

/// Voxel and point totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Those not carved.
    pub voxels: usize,
    /// Voxels at levels 1–3.
    pub confirmed_voxels: usize,
    /// Voxels with the evidence for a level whose points disagree.
    pub conflict_voxels: usize,
    pub points: usize,
    /// Points in confirmed voxels: what an export writes.
    pub confirmed_points: usize,
    /// Voxels removed because surfaces were seen through them.
    pub carved_voxels: usize,
}

/// The sparse grid: a hash map from integer voxel coordinates (board frame)
/// to an index into a `Vec`, so a point remembers its voxel in four bytes.
pub struct VoxelGrid {
    cfg: VoxelCfg,
    /// The edge in use; a changed `cfg.size_mm` waits for an empty grid.
    size: f64,
    cos_view: f32,
    map: HashMap<u64, u32>,
    voxels: Vec<Voxel>,
    /// The previous point's voxel: consecutive points along a stripe mostly
    /// share one, which saves the hash lookup.
    last: Option<(u64, u32)>,
    /// (voxels, points) per state.
    by_state: [(usize, usize); STATES],
    /// Voxels seen through so far, and from where.
    through: HashMap<u32, Vec<V3>>,
    /// A point was refused because the grid is full (since the last clear).
    refused: bool,
}

impl VoxelGrid {
    pub fn new(cfg: VoxelCfg) -> Self {
        VoxelGrid {
            size: sane_size(cfg.size_mm),
            cos_view: cfg.view_angle_deg.to_radians().cos() as f32,
            cfg,
            map: HashMap::new(),
            voxels: Vec::new(),
            last: None,
            by_state: [(0, 0); STATES],
            through: HashMap::new(),
            refused: false,
        }
    }

    /// Apply a new rule. The thresholds re-judge every voxel at once; the
    /// view angle applies to directions seen from now on; the size waits
    /// for an empty grid.
    pub fn configure(&mut self, cfg: VoxelCfg) {
        if cfg == self.cfg {
            return;
        }
        self.cfg = cfg;
        self.cos_view = cfg.view_angle_deg.to_radians().cos() as f32;
        if self.voxels.is_empty() {
            self.size = sane_size(cfg.size_mm);
        }
        self.by_state = [(0, 0); STATES];
        for v in &mut self.voxels {
            if v.state != CARVED {
                v.state = v.judge(&cfg);
            }
            self.by_state[v.state as usize].0 += 1;
            self.by_state[v.state as usize].1 += v.points as usize;
        }
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.voxels.clear();
        self.last = None;
        self.through.clear();
        self.by_state = [(0, 0); STATES];
        self.refused = false;
        self.size = sane_size(self.cfg.size_mm);
    }

    /// Record point `p` (board frame, mm) seen in `frame` by a camera centred
    /// at `cam` (board frame). Returns its voxel, or `None` when the point
    /// cannot be kept: the grid is full and `p` starts a new voxel, or `p`
    /// is not finite, coincides with the camera or lies beyond the
    /// representable ±32767 voxels.
    pub fn add(&mut self, p: V3, frame: u64, cam: V3) -> Option<u32> {
        let dir = normalize(sub(cam, p))?;
        let size = self.size;
        let mut key = [0i16; 3];
        for (k, c) in key.iter_mut().zip(p) {
            let i = (c / size).floor();
            if !(i16::MIN as f64..=i16::MAX as f64).contains(&i) {
                return None; // also NaN
            }
            *k = i as i16;
        }
        let packed = pack(key);
        let idx = match self.last {
            Some((k, i)) if k == packed => i,
            _ => match self.map.get(&packed) {
                Some(&i) => i,
                None => {
                    if self.voxels.len() >= self.cfg.max_voxels {
                        self.refused = true;
                        return None;
                    }
                    let i = self.voxels.len() as u32;
                    self.voxels.push(Voxel::new(key));
                    self.map.insert(packed, i);
                    self.by_state[PENDING as usize].0 += 1;
                    i
                }
            },
        };
        self.last = Some((packed, idx));
        if !self.through.is_empty() {
            // measured again: whatever was seen through it is in doubt
            self.through.remove(&idx);
        }
        let q = [0, 1, 2].map(|a| (p[a] - key[a] as f64 * size) as f32);
        let v = &mut self.voxels[idx as usize];
        let (old, old_points) = (v.state as usize, v.points as usize);
        v.observe(q, frame as u32, dir.map(|c| c as f32), self.cos_view);
        v.state = v.judge(&self.cfg);
        self.by_state[old].0 -= 1;
        self.by_state[old].1 -= old_points;
        self.by_state[v.state as usize].0 += 1;
        self.by_state[v.state as usize].1 += v.points as usize;
        Some(idx)
    }

    /// Remove what this frame saw through. `stripe`: its laser points in
    /// order along the line (camera frame, mm), under a `pose` that can be
    /// trusted; `margin_mm`: how far in front of the surface a voxel must be,
    /// at the least. Returns how many voxels went.
    ///
    /// A ray counts when it ends on a confirmed voxel, in the middle of a
    /// piece of stripe. Only what it passes closely is touched, so a surface
    /// behind an obstacle is safe, and one measured again in between is too.
    pub fn carve(&mut self, pose: &Pose, stripe: &[V3], margin_mm: f64) -> usize {
        let key_of = |u: f64, v: f64| ((u / CARVE_CELL).floor() as i32, (v / CARVE_CELL).floor() as i32);
        let mut hits: HashMap<(i32, i32), Vec<V3>> = HashMap::new();
        // their bounds: nearly every voxel is outside, and needs no look-up
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for w in stripe.windows(3) {
            let [a, b, c] = [w[0], w[1], w[2]];
            let whole = norm(sub(b, a)) <= CARVE_GAP_MM && norm(sub(c, b)) <= CARVE_GAP_MM;
            if whole && b[2] > 1.0 && self.at(pose.to_board(b)).is_some_and(|i| self.confirmed(i)) {
                let (u, v) = (b[0] / b[2], b[1] / b[2]);
                hits.entry(key_of(u, v)).or_default().push([u, v, b[2]]);
                lo = [lo[0].min(u - CARVE_CELL), lo[1].min(v - CARVE_CELL)];
                hi = [hi[0].max(u + CARVE_CELL), hi[1].max(v + CARVE_CELL)];
            }
        }
        if hits.is_empty() {
            return 0;
        }
        // half a voxel's diagonal: its points may lie that much behind their mean
        let margin = margin_mm.max(1.5 * self.size);
        let cam = pose.camera_position();
        let mut gone = Vec::new();
        for (i, vox) in self.voxels.iter().enumerate() {
            if vox.state == CARVED || vox.points == 0 {
                continue;
            }
            let x = pose.to_cam([0, 1, 2].map(|a| vox.key[a] as f64 * self.size + vox.mean[a] as f64));
            if x[2] <= 1.0 {
                continue;
            }
            let (u, v) = (x[0] / x[2], x[1] / x[2]);
            if u < lo[0] || v < lo[1] || u > hi[0] || v > hi[1] {
                continue;
            }
            let (cu, cv) = key_of(u, v);
            let near = CARVE_LATERAL_MM / x[2];
            // the nearest surface seen along this ray: one hit just behind it keeps the voxel
            let depth = (-1..=1)
                .flat_map(|i| (-1..=1).map(move |j| (cu + i, cv + j)))
                .filter_map(|k| hits.get(&k))
                .flatten()
                .filter(|h| (h[0] - u).hypot(h[1] - v) <= near)
                .map(|h| h[2])
                .fold(f64::INFINITY, f64::min);
            if !depth.is_finite() || depth - x[2] <= margin {
                continue;
            }
            let from = self.through.entry(i as u32).or_default();
            if from.iter().all(|&c| norm(sub(c, cam)) >= CARVE_BASELINE_MM) {
                from.push(cam);
                if from.len() >= CARVE_VIEWS {
                    gone.push(i as u32);
                }
            }
        }
        for &i in &gone {
            let v = &mut self.voxels[i as usize];
            self.by_state[v.state as usize].0 -= 1;
            self.by_state[v.state as usize].1 -= v.points as usize;
            v.state = CARVED;
            self.by_state[CARVED as usize].0 += 1;
            self.by_state[CARVED as usize].1 += v.points as usize;
            // later points there get a voxel of their own: these never come back
            self.map.remove(&pack(v.key));
            self.through.remove(&i);
            self.last = None;
        }
        gone.len()
    }

    /// The voxel that holds `p`, if any.
    fn at(&self, p: V3) -> Option<u32> {
        let k = p.map(|c| (c / self.size).floor());
        k.iter().all(|i| (i16::MIN as f64..=i16::MAX as f64).contains(i)).then(|| self.map.get(&pack(k.map(|i| i as i16))).copied())?
    }

    /// Display level (0–3) of voxel `idx`.
    #[inline]
    pub fn level(&self, idx: u32) -> u8 {
        level_of(self.voxels[idx as usize].state)
    }

    /// Whether voxel `idx` is confirmed: its points are exported.
    #[inline]
    pub fn confirmed(&self, idx: u32) -> bool {
        self.level(idx) > 0
    }

    pub fn counts(&self) -> Counts {
        let confirmed = &self.by_state[1..=3];
        Counts {
            voxels: self.voxels.len() - self.by_state[CARVED as usize].0,
            confirmed_voxels: confirmed.iter().map(|s| s.0).sum(),
            conflict_voxels: self.by_state[CONFLICT as usize].0,
            points: self.by_state.iter().map(|s| s.1).sum(),
            confirmed_points: confirmed.iter().map(|s| s.1).sum(),
            carved_voxels: self.by_state[CARVED as usize].0,
        }
    }

    /// A point was refused since the last clear because the grid is full.
    pub fn refused(&self) -> bool {
        self.refused
    }

    pub fn len(&self) -> usize {
        self.voxels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.voxels.is_empty()
    }

    /// The voxel edge in use, mm.
    pub fn size_mm(&self) -> f64 {
        self.size
    }

    /// Up to `n` voxels, strided over the grid, as their points' mean
    /// (board frame) sorted by display level — the live preview. One dot per
    /// voxel, so the picture shows coverage, not where the camera dwelt.
    pub fn sample(&self, n: usize, out: &mut [Vec<[f32; 3]>; LEVELS]) {
        for l in out.iter_mut() {
            l.clear();
        }
        if self.voxels.is_empty() || n == 0 {
            return;
        }
        let step = self.voxels.len().div_ceil(n);
        for v in self.voxels.iter().step_by(step).filter(|v| v.state != CARVED) {
            let c = [0, 1, 2].map(|a| (v.key[a] as f64 * self.size + v.mean[a] as f64) as f32);
            out[level_of(v.state) as usize].push(c);
        }
    }

    /// Bytes allocated for the grid.
    pub fn nbytes(&self) -> usize {
        self.voxels.capacity() * size_of::<Voxel>() + self.map.capacity() * (size_of::<(u64, u32)>() + 1)
            + self.through.capacity() * size_of::<(u32, Vec<V3>)>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{M3, sym3_eigen};

    /// Deterministic noise: xorshift, uniform in [-1, 1).
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }

        /// Roughly normal with unit sigma, never beyond ±3 (sum of three uniforms).
        fn gauss(&mut self) -> f64 {
            self.next() + self.next() + self.next()
        }
    }

    /// A camera 300 mm from the voxel [0, 3)x[0, 3)x[-21, -18), `deg` around
    /// it from straight above (the board's up side is -Z).
    fn cam(deg: f64) -> V3 {
        let a = deg.to_radians();
        [1.5 + 300.0 * a.sin(), 1.5, -19.5 - 300.0 * a.cos()]
    }

    /// One stripe across that voxel: `n` points along x at height `z` (0.05 mm
    /// scatter, at most 0.15), on one of five rows 0.6 mm apart along y.
    fn stripe(g: &mut VoxelGrid, frame: u64, from: V3, z: f64, row: usize, n: usize, noise: &mut Noise) -> usize {
        let y = 0.3 + 0.6 * (row % 5) as f64;
        (0..n)
            .filter(|&i| {
                let x = 0.15 + 2.7 * i as f64 / n as f64;
                g.add([x, y, z + 0.05 * noise.gauss()], frame, from).is_some()
            })
            .count()
    }

    #[test]
    fn one_viewpoint_never_confirms_however_long_it_dwells() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let mut noise = Noise(7);
        for f in 0..200 {
            // a hand-held hover: the camera wanders a few millimetres
            let c = cam(0.0);
            let from = [c[0] + 3.0 * noise.next(), c[1] + 3.0 * noise.next(), c[2] + 3.0 * noise.next()];
            stripe(&mut g, f, from, -19.5, f as usize, 5, &mut noise);
        }
        assert_eq!(g.len(), 1);
        assert_eq!(g.level(0), 0);
        let c = g.counts();
        assert_eq!((c.points, c.confirmed_points, c.confirmed_voxels), (1000, 0, 0));
    }

    #[test]
    fn distinct_viewpoints_confirm_and_more_raise_the_level() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let mut noise = Noise(11);
        let mut frame = 0;
        let mut pass = |g: &mut VoxelGrid, deg: f64, frames: usize| {
            for _ in 0..frames {
                frame += 1;
                stripe(g, frame, cam(deg), -19.5, frame as usize, 4, &mut noise);
            }
        };
        pass(&mut g, 0.0, 3);
        assert_eq!(g.level(0), 0, "one viewpoint");
        pass(&mut g, 12.0, 1);
        assert_eq!(g.level(0), 1, "a second viewpoint 12° away confirms");
        assert_eq!(g.counts().confirmed_points, 16);
        pass(&mut g, -12.0, 1);
        assert_eq!(g.level(0), 2);
        pass(&mut g, 30.0, 1);
        assert_eq!(g.level(0), 3);
        pass(&mut g, -30.0, 1);
        assert_eq!(g.level(0), 3, "three is the top");
        assert!(g.confirmed(0));
    }

    #[test]
    fn viewpoints_closer_than_the_angle_are_one() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let mut noise = Noise(3);
        for f in 0..20 {
            // a slow drift over 7°, under the 8° that makes another viewpoint
            stripe(&mut g, f, cam(7.0 * f as f64 / 19.0), -19.5, f as usize, 4, &mut noise);
        }
        assert_eq!(g.level(0), 0);
    }

    #[test]
    fn a_stray_crossing_is_no_viewpoint() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let mut noise = Noise(5);
        for f in 0..4 {
            stripe(&mut g, f, cam(0.0), -19.5, f as usize, 4, &mut noise);
        }
        // two points from an odd pose 25° away: fewer than min_view_points
        stripe(&mut g, 9, cam(25.0), -19.5, 1, 2, &mut noise);
        assert_eq!(g.level(0), 0);
        stripe(&mut g, 10, cam(25.0), -19.5, 2, 1, &mut noise);
        assert_eq!(g.level(0), 1, "the third point makes it a viewpoint");
    }

    #[test]
    fn disagreeing_observations_conflict_until_outweighed() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let mut noise = Noise(13);
        let (z, bad) = (-20.6, -20.6 + 1.6);
        for f in 0..5 {
            stripe(&mut g, f, cam(0.0), z, f as usize, 8, &mut noise);
        }
        // another viewpoint sees the same rows 1.6 mm higher: a bad pose
        for f in 5..10 {
            stripe(&mut g, f, cam(15.0), bad, f as usize, 8, &mut noise);
        }
        assert_eq!(g.len(), 1);
        let c = g.counts();
        let t = g.voxels[0].thickness_sq().sqrt();
        assert_eq!((g.level(0), c.conflict_voxels, c.confirmed_points), (0, 1, 0), "thickness {t}");
        // later passes agree with the first: the stray stripes are outvoted
        for f in 10..60 {
            stripe(&mut g, f, cam(if f % 2 == 0 { -15.0 } else { 30.0 }), z, f as usize, 8, &mut noise);
        }
        let c = g.counts();
        let t = g.voxels[0].thickness_sq().sqrt();
        assert!(g.confirmed(0) && c.conflict_voxels == 0, "thickness {t}");
        assert_eq!(c.confirmed_points, c.points);
    }

    #[test]
    fn side_by_side_stripes_cannot_be_judged_finer_than_the_voxel() {
        // two views' stripes on two rows only, 1.6 mm apart in height: as
        // consistent with a steep surface as with two layers, so it passes
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let mut noise = Noise(31);
        for f in 0..3 {
            stripe(&mut g, f, cam(0.0), -20.6, 0, 8, &mut noise);
            stripe(&mut g, 10 + f, cam(15.0), -19.0, 1, 8, &mut noise);
        }
        assert!(g.confirmed(0));
    }

    #[test]
    fn thickness_is_the_rms_distance_from_the_best_fit_plane() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        // a plane tilted 30° about x through the voxel centre, points ±0.3 mm off it alternately
        let (s, c) = (30f64.to_radians().sin(), 30f64.to_radians().cos());
        for i in 0..200u64 {
            let (u, v) = (0.15 + 2.7 * (i % 20) as f64 / 20.0, -1.2 + 2.4 * (i / 20) as f64 / 10.0);
            let off = if i % 2 == 0 { 0.3 } else { -0.3 };
            let p = [u, 1.5 + v * c - off * s, -19.5 + v * s + off * c];
            g.add(p, i, cam(0.0)).unwrap();
        }
        assert_eq!(g.len(), 1);
        let t = g.voxels[0].thickness_sq().sqrt();
        assert!((t - 0.3).abs() < 0.01, "{t}");
    }

    #[test]
    fn smallest_eigenvalue_matches_jacobi() {
        let mut noise = Noise(99);
        for _ in 0..500 {
            // a random covariance A·Aᵀ
            let a: M3 = [[0; 3]; 3].map(|r| r.map(|_: i32| noise.next()));
            let mut m = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] = (0..3).map(|k| a[i][k] * a[j][k]).sum();
                }
            }
            let (vals, _) = sym3_eigen(&m);
            let got = smallest_eigenvalue([m[0][0], m[0][1], m[0][2], m[1][1], m[1][2], m[2][2]]);
            assert!((got - vals[2]).abs() < 1e-7 * (1.0 + vals[0]), "{got} vs {vals:?}");
        }
        assert_eq!(smallest_eigenvalue([2.0, 0.0, 0.0, 0.5, 0.0, 3.0]), 0.5);
        assert!((smallest_eigenvalue([1.0, 0.0, 0.0, 1.0, 0.0, 1.0]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn counts_track_every_transition() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let mut noise = Noise(17);
        let (mut n, mut saw_conflict) = (0, false);
        for f in 0..60u64 {
            // a row of voxels, a viewpoint change every 10 frames; a quarter of
            // the first 20 frames 1.6 mm off (a conflict, outvoted later),
            // frame 33 far off (a pending ghost)
            let deg = [0.0, 20.0, -20.0, 40.0, -40.0, 10.0][f as usize / 10];
            let z = match f {
                33 => -15.0,
                _ if f < 20 && f % 4 == 1 => -19.0,
                _ => -20.6,
            };
            for x in 0..30 {
                for i in 0..4 {
                    let p = [x as f64 * 0.7 + 0.1 * i as f64, (f % 5) as f64 * 0.6 + 0.3, z + 0.05 * noise.gauss()];
                    n += g.add(p, f, cam(deg)).is_some() as usize;
                }
            }
            let c = g.counts();
            let mut by_hand = Counts { voxels: g.len(), points: n, ..Counts::default() };
            for v in &g.voxels {
                by_hand.confirmed_voxels += (level_of(v.state) > 0) as usize;
                by_hand.conflict_voxels += (v.state == CONFLICT) as usize;
                by_hand.confirmed_points += if level_of(v.state) > 0 { v.points as usize } else { 0 };
            }
            assert_eq!(c, by_hand, "frame {f}");
            saw_conflict |= c.conflict_voxels > 0;
        }
        let c = g.counts();
        assert!(saw_conflict);
        assert!(c.confirmed_voxels > 0 && c.conflict_voxels == 0 && c.confirmed_points < c.points, "{c:?}");
    }

    #[test]
    fn a_full_grid_refuses_new_voxels_only() {
        let mut g = VoxelGrid::new(VoxelCfg { max_voxels: 2, ..VoxelCfg::default() });
        let c = cam(0.0);
        assert_eq!(g.add([0.5, 0.5, -19.5], 1, c), Some(0));
        assert_eq!(g.add([3.5, 0.5, -19.5], 1, c), Some(1));
        assert_eq!(g.add([6.5, 0.5, -19.5], 1, c), None);
        assert!(g.refused());
        assert_eq!(g.add([0.6, 0.5, -19.5], 2, c), Some(0), "existing voxels keep collecting");
        assert_eq!(g.counts().points, 3);
        g.clear();
        assert!(!g.refused() && g.is_empty() && g.counts() == Counts::default());
    }

    #[test]
    fn keys_cover_negative_coordinates_and_refuse_the_unrepresentable() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let c = cam(0.0);
        let a = g.add([-0.1, 0.0, -19.5], 1, c).unwrap();
        let b = g.add([0.1, 0.0, -19.5], 1, c).unwrap();
        let d = g.add([-2.9, 0.0, -19.5], 1, c).unwrap();
        assert!(a != b && a == d, "floor, not truncation, at the origin");
        assert_eq!(g.add([f64::NAN, 0.0, -19.5], 1, c), None);
        assert_eq!(g.add([1e6, 0.0, -19.5], 1, c), None);
        assert_eq!(g.add(c, 1, c), None, "a point at the camera has no direction");
        assert_eq!(g.len(), 2);
    }

    #[test]
    fn reconfiguring_rejudges_and_a_new_size_waits_for_a_clear() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let mut noise = Noise(23);
        for f in 0..4 {
            stripe(&mut g, f, cam(0.0), -19.5, f as usize, 4, &mut noise);
        }
        assert_eq!(g.counts().confirmed_points, 0);
        g.configure(VoxelCfg { min_views: 1, size_mm: 4.0, ..VoxelCfg::default() });
        assert_eq!(g.level(0), 1, "agreement across frames alone is enough now");
        assert_eq!(g.counts().confirmed_points, 16);
        assert_eq!(g.size_mm(), 3.0, "the filled voxels cannot be re-cut");
        g.clear();
        assert_eq!(g.size_mm(), 4.0);
        g.configure(VoxelCfg { size_mm: f64::NAN, ..VoxelCfg::default() });
        assert_eq!(g.size_mm(), 0.1);
    }

    #[test]
    fn samples_are_voxel_means_by_level() {
        let mut g = VoxelGrid::new(VoxelCfg::default());
        let mut noise = Noise(29);
        for f in 0..3 {
            stripe(&mut g, f, cam(0.0), -19.5, f as usize, 4, &mut noise);
        }
        stripe(&mut g, 3, cam(20.0), -19.5, 3, 4, &mut noise);
        g.add([10.5, 0.5, -19.5], 4, cam(0.0)).unwrap(); // a second, pending voxel
        let mut out: [Vec<[f32; 3]>; LEVELS] = Default::default();
        g.sample(100, &mut out);
        assert_eq!(out.each_ref().map(Vec::len), [1, 1, 0, 0]);
        // the mean of the 4x4 points the stripes put in: x 0.15..2.175, y 0.3..2.1
        let m = out[1][0];
        assert!((m[0] - 1.1625).abs() < 1e-3 && (m[1] - 1.2).abs() < 1e-3 && (m[2] + 19.5).abs() < 0.1, "{m:?}");
        assert_eq!(out[0][0], [10.5, 0.5, -19.5]);
        g.sample(1, &mut out);
        assert_eq!(out.iter().map(Vec::len).sum::<usize>(), 1);
    }
}
