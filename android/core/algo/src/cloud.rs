//! The accumulated scan: XYZ (board frame, mm) + RGB, exportable as a binary
//! little-endian PLY (exports use a Z-up frame over the board, see
//! [`FaceOutFrame::cornered`]).
//!
//! Every point is kept at full detail together with its voxel in the
//! consensus grid ([`crate::voxel`]), and every export writes only the
//! points whose voxel is confirmed: the raw cloud includes what is still
//! pending, the files never do. A voxel confirmed later brings all its
//! earlier points along, so nothing gathered while it was pending is lost.

use std::io::{self, Write};

use crate::geom::{FaceOutFrame, Pose, V3};
use crate::voxel::{LEVELS, VoxelCfg, VoxelGrid};

pub struct PointCloud {
    pub max_points: usize,
    xyz: Vec<[f32; 3]>,
    rgb: Vec<[u8; 3]>,
    /// Each point's voxel in `grid`.
    vox: Vec<u32>,
    grid: VoxelGrid,
    /// A point was refused since the last clear because `max_points` is reached.
    full: bool,
}

impl PointCloud {
    /// Bytes per point in the PLY.
    pub const BYTES_PER_POINT: usize = 3 * 4 + 3;

    pub fn new(max_points: usize) -> Self {
        PointCloud {
            max_points,
            xyz: Vec::new(),
            rgb: Vec::new(),
            vox: Vec::new(),
            grid: VoxelGrid::new(VoxelCfg::default()),
            full: false,
        }
    }

    /// The consensus rule; see [`VoxelGrid::configure`].
    pub fn configure_voxels(&mut self, cfg: VoxelCfg) {
        self.grid.configure(cfg);
    }

    /// Add a point `p` seen in `frame` by a camera centred at `cam` (both in
    /// the board frame). Returns false when it is not kept: the cloud or the
    /// voxel grid is full, or the point is unusable (see [`VoxelGrid::add`]).
    #[inline]
    pub fn push(&mut self, p: V3, rgb: [u8; 3], frame: u64, cam: V3) -> bool {
        if self.xyz.len() >= self.max_points {
            self.full = true;
            return false;
        }
        let Some(v) = self.grid.add(p, frame, cam) else { return false };
        self.xyz.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        self.rgb.push(rgb);
        self.vox.push(v);
        true
    }

    /// Remove the points a surface was seen through; see [`VoxelGrid::carve`].
    /// They stay in memory, and out of every export and picture.
    pub fn carve(&mut self, pose: &Pose, stripe: &[V3], margin_mm: f64) -> usize {
        self.grid.carve(pose, stripe, margin_mm)
    }

    pub fn clear(&mut self) {
        self.xyz.clear();
        self.rgb.clear();
        self.vox.clear();
        self.grid.clear();
        self.full = false;
    }

    /// All points held, pending ones included.
    pub fn len(&self) -> usize {
        self.xyz.len()
    }

    pub fn is_empty(&self) -> bool {
        self.xyz.is_empty()
    }

    /// Every point held (board frame, mm), pending ones included, in the
    /// order they came.
    pub fn points(&self) -> &[[f32; 3]] {
        &self.xyz
    }

    /// Points of confirmed voxels: what an export writes.
    pub fn confirmed_len(&self) -> usize {
        self.grid.counts().confirmed_points
    }

    /// The consensus grid, for its counts.
    pub fn voxels(&self) -> &VoxelGrid {
        &self.grid
    }

    /// Points are being refused for lack of room (the cloud's or the grid's).
    pub fn full(&self) -> bool {
        self.full || self.grid.refused()
    }

    /// Bytes allocated: the points, their voxel indices and the grid.
    pub fn nbytes(&self) -> usize {
        self.xyz.capacity() * 12 + self.rgb.capacity() * 3 + self.vox.capacity() * 4 + self.grid.nbytes()
    }

    /// Up to `n` voxels for the live preview, by display level (see
    /// [`VoxelGrid::sample`]).
    pub fn sample(&self, n: usize, out: &mut [Vec<[f32; 3]>; LEVELS]) {
        self.grid.sample(n, out);
    }

    /// Write the confirmed points as binary PLY (same layout the desktop prototype exported).
    pub fn write_ply(&self, w: &mut impl Write) -> io::Result<usize> {
        self.write_ply_with(w, |p| *p)
    }

    /// The same PLY with the points expressed in `frame`.
    pub fn write_ply_in(&self, w: &mut impl Write, frame: &FaceOutFrame) -> io::Result<usize> {
        self.write_ply_with(w, |p| frame.point([p[0] as f64, p[1] as f64, p[2] as f64]).map(|v| v as f32))
    }

    fn write_ply_with(&self, w: &mut impl Write, map: impl Fn(&[f32; 3]) -> [f32; 3]) -> io::Result<usize> {
        // counted from the points themselves: the header must match the body
        let n = self.vox.iter().filter(|&&v| self.grid.confirmed(v)).count();
        write!(
            w,
            "ply\nformat binary_little_endian 1.0\nelement vertex {n}\n\
             property float x\nproperty float y\nproperty float z\n\
             property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )?;
        let mut buf = Vec::with_capacity(64 * 1024);
        for ((p, c), &v) in self.xyz.iter().zip(&self.rgb).zip(&self.vox) {
            if !self.grid.confirmed(v) {
                continue;
            }
            for x in map(p) {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            buf.extend_from_slice(c);
            if buf.len() >= 60 * 1024 {
                w.write_all(&buf)?;
                buf.clear();
            }
        }
        w.write_all(&buf)?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cloud that confirms every point at once: these tests are about the
    /// file, not the consensus.
    fn open_cloud(max_points: usize) -> PointCloud {
        let mut c = PointCloud::new(max_points);
        c.configure_voxels(VoxelCfg::every_point());
        c
    }

    const CAM: V3 = [0.0, 0.0, -400.0];

    #[test]
    fn ply_has_header_and_packed_records() {
        let mut c = open_cloud(10);
        c.push([1.0, 2.0, 3.0], [10, 20, 30], 1, CAM);
        c.push([-1.5, 0.0, 9.25], [255, 0, 1], 1, CAM);
        let mut out = Vec::new();
        assert_eq!(c.write_ply(&mut out).unwrap(), 2);
        let text = String::from_utf8_lossy(&out);
        let header_end = text.find("end_header\n").unwrap() + "end_header\n".len();
        assert!(text.starts_with("ply\nformat binary_little_endian 1.0\nelement vertex 2\n"));
        let body = &out[header_end..];
        assert_eq!(body.len(), 2 * PointCloud::BYTES_PER_POINT);
        assert_eq!(f32::from_le_bytes(body[0..4].try_into().unwrap()), 1.0);
        assert_eq!(&body[12..15], &[10, 20, 30]);
        assert_eq!(f32::from_le_bytes(body[23..27].try_into().unwrap()), 9.25);
    }

    #[test]
    fn ply_in_a_face_out_frame() {
        let mut c = open_cloud(10);
        c.push([10.0, 20.0, -3.0], [1, 2, 3], 1, CAM); // 3 mm above the board (camera side is -Z)
        let mut out = Vec::new();
        c.write_ply_in(&mut out, &FaceOutFrame::centred(100.0, 60.0)).unwrap();
        let body = &out[out.len() - PointCloud::BYTES_PER_POINT..];
        let f = |i: usize| f32::from_le_bytes(body[i..i + 4].try_into().unwrap());
        assert_eq!((f(0), f(4), f(8)), (-40.0, 10.0, 3.0));
    }

    #[test]
    fn ply_in_the_cornered_frame_stands_on_the_board() {
        let mut c = open_cloud(10);
        c.push([1.0, 2.0, -3.0], [10, 20, 30], 1, CAM); // 3 mm above the board (camera side is -Z)
        c.push([-1.5, 0.0, 9.25], [255, 0, 1], 1, CAM);
        let mut out = Vec::new();
        c.write_ply_in(&mut out, &FaceOutFrame::cornered(100.0)).unwrap();
        let body = &out[out.len() - 2 * PointCloud::BYTES_PER_POINT..];
        let f = |i: usize| f32::from_le_bytes(body[i..i + 4].try_into().unwrap());
        assert_eq!((f(0), f(4), f(8)), (1.0, 98.0, 3.0)); // Z up, Y from the far edge
        assert_eq!((f(15), f(19), f(23)), (-1.5, 100.0, -9.25));
    }

    #[test]
    fn capacity_and_sampling() {
        let mut c = PointCloud::new(5);
        for i in 0..8 {
            c.push([i as f64 * 10.0, 0.0, -5.0], [0; 3], i, CAM);
        }
        assert_eq!(c.len(), 5);
        assert!(c.full());
        let mut s: [Vec<[f32; 3]>; LEVELS] = Default::default();
        c.sample(2, &mut s);
        let n: usize = s.iter().map(Vec::len).sum();
        assert!(n <= 2 && n > 0 && s[0].len() == n, "one look each: all pending");
        c.clear();
        assert!(c.is_empty() && !c.full());
    }

    /// Deterministic noise: xorshift, uniform in [-1, 1).
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }
    }

    /// A hand scan of a 40x40 mm plateau 20 mm above the board, as the
    /// engine would push it: the stripe sweeps it at 0.6 mm per frame in
    /// passes from three places, every point with 0.35 mm of scatter, plus
    /// one frame whose pose was 4 mm off.
    #[test]
    fn only_points_independent_passes_agree_on_are_exported() {
        let mut c = PointCloud::new(1_000_000);
        let mut noise = Noise(41);
        let gauss = |n: &mut Noise| 0.35 * (n.next() + n.next() + n.next());
        let plateau = -20.0;
        let mut frame = 0;
        let mut pass = |c: &mut PointCloud, from: V3, z_err: f64, frames: usize| {
            for k in 0..frames {
                frame += 1;
                let x = 0.6 * k as f64;
                // one stripe across the plateau, a point every 0.4 mm
                for j in 0..100 {
                    let y = 0.4 * j as f64;
                    c.push([x + gauss(&mut noise), y, plateau + z_err + gauss(&mut noise)], [200, 0, 0], frame, from);
                }
            }
        };
        // one slow pass: 6700 points, none of them confirmed
        pass(&mut c, [20.0, 20.0, -320.0], 0.0, 67);
        assert_eq!((c.len(), c.confirmed_len()), (6700, 0));
        let mut out = Vec::new();
        assert_eq!(c.write_ply(&mut out).unwrap(), 0, "nothing confirmed yet");
        // the bad frame
        let before = c.len();
        pass(&mut c, [20.0, 20.0, -320.0], 4.0, 1);
        let ghost = before..c.len();
        // two more passes from 25° to either side confirm the plateau
        pass(&mut c, [160.0, 20.0, -290.0], 0.0, 67);
        pass(&mut c, [-120.0, 20.0, -290.0], 0.0, 67);
        let n = c.confirmed_len();
        assert!(n > c.len() / 2, "{n} of {} confirmed", c.len());
        assert!(c.voxels().counts().conflict_voxels < c.voxels().len() / 20, "{:?}", c.voxels().counts());

        let mut out = Vec::new();
        assert_eq!(c.write_ply(&mut out).unwrap(), n);
        let header_end = out.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
        let body = &out[header_end..];
        assert_eq!(body.len(), n * PointCloud::BYTES_PER_POINT);
        let zs: Vec<f32> = body.chunks(PointCloud::BYTES_PER_POINT).map(|r| f32::from_le_bytes(r[8..12].try_into().unwrap())).collect();
        // the ghost stripe's voxels, 4 mm up, were seen from one place only
        let ghost_kept = ghost.filter(|&i| c.grid.confirmed(c.vox[i])).count();
        assert_eq!(ghost_kept, 0);
        let worst = zs.iter().map(|z| (z - plateau as f32).abs()).fold(0.0, f32::max);
        assert!(worst < 2.0, "an exported point {worst} mm off the plateau");
    }

    /// A wall 40 mm behind a ghost that three passes agreed on (a reflection).
    fn wall_and_ghost() -> PointCloud {
        let mut c = PointCloud::new(1_000_000);
        let mut noise = Noise(7);
        for (pass, from) in [[20.0, 20.0, -320.0], [160.0, 20.0, -290.0], [-120.0, 20.0, -290.0]].into_iter().enumerate() {
            for k in 0..67 {
                for j in 0..100 {
                    let (x, y) = (0.6 * k as f64, 0.4 * j as f64);
                    let frame = (pass * 100 + k) as u64;
                    c.push([x, y, -10.0 + 0.3 * noise.next()], [200, 0, 0], frame, from);
                    if (15.0..25.0).contains(&x) && (15.0..25.0).contains(&y) {
                        c.push([x, y, -50.0 + 0.3 * noise.next()], [0, 200, 0], frame, from);
                    }
                }
            }
        }
        c
    }

    /// Looking straight down from `from`; the stripe across the wall at `x`.
    fn look(from: V3, x: f64) -> (Pose, Vec<V3>) {
        let pose = Pose { r: crate::geom::IDENTITY, t: from.map(|v| -v) };
        (pose, (0..100).map(|j| pose.to_cam([x, 0.4 * j as f64, -10.0])).collect())
    }

    fn ghosts(c: &PointCloud) -> usize {
        c.xyz.iter().zip(&c.vox).filter(|(p, v)| p[2] < -30.0 && c.grid.confirmed(**v)).count()
    }

    #[test]
    fn a_ghost_the_wall_is_seen_through_is_removed_for_good() {
        let mut c = wall_and_ghost();
        let (wall, ghost) = (c.confirmed_len() - ghosts(&c), ghosts(&c));
        assert!(ghost > 300, "{ghost}");
        let sweep = |c: &mut PointCloud, from: V3| {
            (0..80).map(|k| look(from, 0.5 * k as f64)).map(|(p, s)| c.carve(&p, &s, 2.5)).sum::<usize>()
        };
        // however often, one place is one opinion, and so is one 10 mm beside it
        for _ in 0..5 {
            assert_eq!(sweep(&mut c, [20.0, 20.0, -330.0]), 0);
            assert_eq!(sweep(&mut c, [30.0, 20.0, -330.0]), 0);
        }
        assert_eq!(sweep(&mut c, [50.0, 20.0, -330.0]), 0);
        assert!(sweep(&mut c, [-10.0, 20.0, -330.0]) > 0);
        assert!(ghosts(&c) * 20 < ghost, "{} of {ghost} left", ghosts(&c));
        assert_eq!(c.confirmed_len() - ghosts(&c), wall, "the wall lost nothing");
        assert_eq!(c.voxels().counts().points, c.len());
        // one stray point there brings none of the old ones back
        let before = c.confirmed_len();
        c.push([20.0, 20.0, -50.0], [0; 3], 900, [20.0, 20.0, -320.0]);
        assert_eq!(c.confirmed_len(), before);
        // and the rule, changed, does not either
        c.configure_voxels(VoxelCfg { min_frames: 2, ..VoxelCfg::default() });
        assert!(ghosts(&c) * 20 < ghost);
    }

    #[test]
    fn what_is_behind_or_measured_again_stays() {
        let mut c = wall_and_ghost();
        // the stripe on the near patch: the wall behind it is hidden, not absent
        let n = c.confirmed_len();
        for dx in [0.0, 30.0, -30.0, 60.0] {
            for k in 0..20 {
                let pose = Pose { r: crate::geom::IDENTITY, t: [-20.0 - dx, -20.0, 330.0] };
                let s: Vec<V3> = (0..25).map(|j| pose.to_cam([15.0 + 0.5 * k as f64, 15.0 + 0.4 * j as f64, -50.0])).collect();
                assert_eq!(c.carve(&pose, &s, 2.5), 0);
            }
        }
        assert_eq!(c.confirmed_len(), n);
        // a point measured on it between the looks: it is there after all
        for (i, dx) in [0.0, 30.0, -30.0, 60.0].into_iter().enumerate() {
            let (p, s) = look([20.0 + dx, 20.0, -330.0], 20.0);
            c.carve(&p, &s, 2.5);
            for a in 0..34 {
                for b in 0..34 {
                    c.push([15.0 + 0.3 * a as f64, 15.0 + 0.3 * b as f64, -50.0], [0; 3], 500 + i as u64, [20.0, 20.0, -320.0]);
                }
            }
        }
        assert_eq!(c.voxels().counts().carved_voxels, 0);
    }

    #[test]
    fn a_steep_side_does_not_carve_itself() {
        // a wall at 70 deg to the rays, scanned and then seen from four places
        let mut c = PointCloud::new(1_000_000);
        let mut noise = Noise(11);
        let on = |s: f64, y: f64| [20.0 + 0.342 * s, y, -60.0 + 0.94 * s];
        let froms = [[0.0, 20.0, -330.0], [40.0, 60.0, -320.0], [-60.0, -20.0, -320.0], [30.0, 20.0, -340.0]];
        for (pass, from) in froms.into_iter().enumerate() {
            for k in 0..100 {
                for j in 0..80 {
                    let p = on(0.5 * k as f64, 0.5 * j as f64);
                    c.push([p[0] + 0.3 * noise.next(), p[1], p[2]], [0; 3], (pass * 200 + k) as u64, from);
                }
            }
        }
        let n = c.confirmed_len();
        assert!(n > c.len() / 2);
        for from in froms {
            let pose = Pose { r: crate::geom::IDENTITY, t: [-from[0], -from[1], -from[2]] };
            for k in 0..100 {
                // each stripe 0.3 mm off, as a real one is
                let s: Vec<V3> = (0..80).map(|j| on(0.5 * k as f64, 0.5 * j as f64)).map(|p| pose.to_cam([p[0] + 0.3, p[1], p[2]])).collect();
                c.carve(&pose, &s, 2.5);
            }
        }
        let lost = n - c.confirmed_len();
        assert!(lost * 100 < n, "{lost} of {n} points of a real surface removed");
    }
}
