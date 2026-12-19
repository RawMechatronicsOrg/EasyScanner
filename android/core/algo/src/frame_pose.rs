//! Which pose a frame gets: the board's own, or the ring markers'.
//!
//! The app finds the board and solves it (that part is OpenCV's and differs
//! by platform); from there on both apps ask [`PoseSource`]. It keeps the
//! board's pose when that is good, looks for ring markers when it is not
//! ([`crate::marker_map`]), and learns the markers' places from the frames
//! the scan gate accepts.

use crate::gate::GateCfg;
use crate::geom::{Intrinsics, Pose, V3};
use crate::imu::Hints;
use crate::marker_map::{MarkerCfg, MarkerMap, Sight, sightings};
use crate::precision::{CORNER_PX, board_sigma_mm};
use crate::ring::{CodeTable, RingDetector, RingMarker, RingParams};
use crate::volume::Volume;

/// A frame's pose (board→camera) and what speaks for it.
#[derive(Clone, Copy, Debug)]
pub struct FramePose {
    pub pose: Pose,
    pub reproj_rms: f64,
    /// Runner-up solution's error over this one's: ≫1 unambiguous, ≈1
    /// near-frontal and genuinely flippable. `None` without a runner-up to
    /// compare with.
    pub margin: Option<f64>,
    /// Board corners in view.
    pub corners: usize,
    /// How far it may put a point where objects stand off (mm, 1 sigma);
    /// `None` when its points do not fix it.
    pub sigma_mm: Option<f64>,
    /// From the marker map, not from the board alone.
    pub from_markers: bool,
}

impl FramePose {
    /// A pose solved on the board's `corners` (board frame, mm, and pixels).
    pub fn of_board(k: &Intrinsics, pose: Pose, reproj_rms: f64, margin: Option<f64>, corners: &[(V3, [f64; 2])], volume: &Volume) -> Self {
        let sigma_mm = board_sigma_mm(k, &pose, corners, reproj_rms, CORNER_PX, &volume.probes());
        FramePose { pose, reproj_rms, margin, corners: corners.len(), sigma_mm, from_markers: false }
    }

    /// Good enough to calibrate by: what is fitted to it outlives the frame.
    /// The iOS app's limits for a frame of the laser plane's calibration.
    pub fn calibrates(&self) -> bool {
        !self.from_markers
            && self.corners >= 8
            && self.reproj_rms <= 1.25
            && self.margin.is_some_and(|m| m >= 3.0)
            && self.sigma_mm.is_some_and(|s| s <= 1.5)
    }
}

/// While the board alone gives a good pose, ring markers are only looked for
/// to map them, and every third frame is plenty for that.
const MAPPING_FRAMES: u64 = 3;
/// A pose older than this says nothing about where the camera is now.
const LAST_POSE_NS: i64 = 500_000_000;

/// One frame as [`PoseSource::solve`] needs it.
pub struct Frame<'a> {
    pub ts_ns: i64,
    /// The luma plane, row-strided.
    pub luma: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub k: &'a Intrinsics,
    /// The board corners in view (board frame, mm) and their pixels, whether
    /// or not they made a pose.
    pub corners: &'a [(V3, [f64; 2])],
    /// All the corners the board has.
    pub board_corners: usize,
}

pub struct PoseSource {
    rings: RingDetector,
    found: Vec<RingMarker>,
    /// In the last frame searched (not every one is).
    seen: usize,
    sights: Vec<Sight>,
    map: MarkerMap,
    last: Option<(i64, Pose)>,
    /// The board alone was good enough in the last frame.
    board_ok: bool,
    frames: u64,
}

impl Default for PoseSource {
    fn default() -> Self {
        PoseSource {
            rings: RingDetector::new(CodeTable::builtin()),
            found: Vec::new(),
            seen: 0,
            sights: Vec::new(),
            map: MarkerMap::default(),
            last: None,
            board_ok: false,
            frames: 0,
        }
    }
}

impl PoseSource {
    /// Forget where the markers are: another scene, board or camera model.
    pub fn forget(&mut self) {
        self.map.clear();
    }

    pub fn rings_seen(&self) -> usize {
        self.seen
    }

    pub fn map(&self) -> &MarkerMap {
        &self.map
    }

    /// The frame's pose: `board` (the board's own, if it was solved) when the
    /// scan gate would take it, else the marker map's when that is tight
    /// enough, else `board` after all.
    pub fn solve(&mut self, cfg: &MarkerCfg, gate: &GateCfg, f: &Frame, board: Option<FramePose>, hints: &Hints, volume: &Volume) -> Option<FramePose> {
        self.board_ok = board.as_ref().is_some_and(|p| suffices(gate, f.board_corners, p));
        self.look_for_rings(cfg, f);
        let pose = if self.board_ok { board } else { self.by_markers(cfg, gate, f, board, hints, volume) };
        if let Some(p) = &pose {
            self.last = Some((f.ts_ns, p.pose));
        }
        pose
    }

    fn look_for_rings(&mut self, cfg: &MarkerCfg, f: &Frame) {
        self.sights.clear();
        if !cfg.enabled {
            self.seen = 0;
            return;
        }
        self.frames += 1;
        // without two of them on the map there is no pose to be had from any
        let needed = !self.board_ok && self.map.mapped().nth(1).is_some();
        if needed || self.frames.is_multiple_of(MAPPING_FRAMES) {
            self.rings.detect(f.luma, f.width, f.height, f.stride, &RingParams::default(), &mut self.found);
            self.seen = self.found.len();
            self.sights = sightings(&self.found);
        }
    }

    fn by_markers(&self, cfg: &MarkerCfg, gate: &GateCfg, f: &Frame, board: Option<FramePose>, hints: &Hints, volume: &Volume) -> Option<FramePose> {
        if self.sights.is_empty() {
            return board;
        }
        let prev = self.last.filter(|(t, _)| (0..=LAST_POSE_NS).contains(&(f.ts_ns - t))).map(|(_, p)| p);
        let locate = |corners: &[(V3, [f64; 2])]| {
            self.map.locate(cfg, f.k, &self.sights, corners, prev.as_ref(), hints, &volume.probes()).map(|m| FramePose {
                pose: m.pose,
                reproj_rms: m.reproj_rms,
                margin: Some(m.margin),
                corners: corners.len(),
                sigma_mm: Some(m.sigma_mm),
                from_markers: true,
            })
        };
        let firm = |p: &FramePose| p.reproj_rms <= gate.max_reproj_px && p.sigma_mm.is_some_and(|s| s <= gate.max_sigma_mm);
        // what is left of the board helps, unless it is what went wrong: a corner half
        // under the object is found in the wrong place, and then the markers do better alone
        let with_board = locate(f.corners);
        with_board
            .filter(firm)
            .or_else(|| if f.corners.is_empty() { None } else { locate(&[]).filter(firm) })
            .or(board)
            .or(with_board)
    }

    /// The scan gate accepted the frame last solved, on `pose`: it is good
    /// enough to place the markers by, when it is the board's own. With the
    /// gate off every frame is accepted and none says that, so nothing is
    /// learned.
    pub fn accepted(&mut self, cfg: &MarkerCfg, gate: &GateCfg, k: &Intrinsics, pose: &FramePose) {
        if self.board_ok && gate.enabled && !pose.from_markers {
            self.map.learn(cfg, k, &pose.pose, &self.sights);
        }
    }
}

/// The board alone gives a pose the scan gate would take: enough corners, a
/// close fit and no second tilt that fits nearly as well.
fn suffices(g: &GateCfg, board_corners: usize, p: &FramePose) -> bool {
    p.corners >= g.required_corners(board_corners)
        && p.reproj_rms <= g.max_reproj_px
        && p.margin.is_some_and(|m| m >= g.min_margin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{mat_mul, mat_vec, rodrigues, sub};

    const K: Intrinsics = Intrinsics { fx: 1000.0, fy: 1000.0, cx: 640.0, cy: 480.0, dist: [0.0; 5], width: 1280.0, height: 960.0 };

    fn camera(turn: f64) -> Pose {
        let r = mat_mul(&rodrigues([0.5, 0.0, 0.0]), &rodrigues([0.0, turn, 0.0]));
        Pose { r, t: sub([0.0, 0.0, 420.0], mat_vec(&r, [135.0, 180.0, 0.0])) }
    }

    #[test]
    fn a_misplaced_board_corner_does_not_spoil_the_markers_pose() {
        let (cfg, gate) = (MarkerCfg { enabled: true, ..Default::default() }, GateCfg::default());
        let volume = Volume { board_w: 270.0, board_h: 360.0, margin: 20.0, height: 200.0 };
        let places = [[0.0, 40.0, 0.0], [300.0, 60.0, 0.0], [290.0, 320.0, 0.0], [10.0, 300.0, 0.0], [135.0, 180.0, -60.0]];
        let see = |p: &Pose| -> Vec<Sight> {
            places.iter().zip(0..).map(|(&x, id)| Sight { id, uv: K.project(p.to_cam(x)).unwrap() }).collect()
        };
        let mut s = PoseSource::default();
        for i in 0..30 {
            let p = camera(-0.3 + 0.02 * i as f64);
            s.map.learn(&cfg, &K, &p, &see(&p));
        }
        let truth = camera(0.35);
        s.sights = see(&truth);
        let mut corners: Vec<(V3, [f64; 2])> = (1..5)
            .flat_map(|i| (1..3).map(move |j| [45.0 * i as f64, 45.0 * j as f64, 0.0]))
            .map(|x| (x, K.project(truth.to_cam(x)).unwrap()))
            .collect();
        corners[3].1[0] += 12.0;
        let f = Frame { ts_ns: 1, luma: &[], width: 0, height: 0, stride: 0, k: &K, corners: &corners, board_corners: 35 };
        let p = s.by_markers(&cfg, &gate, &f, None, &Hints::default(), &volume).unwrap();
        assert!(p.from_markers && p.corners == 0 && p.reproj_rms < 0.3, "{p:?}");
        assert!(crate::gate::displacement(&truth, &p.pose, &volume.probes()) < 0.5);
    }
}
