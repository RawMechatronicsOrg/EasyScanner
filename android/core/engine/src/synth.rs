//! A synthetic camera for tests: frames of the ChArUco board seen from a
//! known pose with a known camera model, the laser stripe where a known
//! plane meets what the camera sees, and optionally a block standing on the
//! board for the laser to scan. Frames come as RGB or as camera-ISP-like YUV
//! 4:2:0 (full-range BT.601, 2x2-averaged chroma), the engine's input.
//!
//! A frame is seen from one pose ([`Renderer::render`]) or, as a phone's
//! rolling shutter sees a moving camera, each row from the pose of its own
//! time and averaged over its exposure ([`Renderer::render_moving`]).
//!
//! The engine's end-to-end tests use it, and with the feature `synth` other
//! crates' tests do too (the host's replay of a synthetic capture).

use opencv::core::{self, Mat, Scalar, Size};
use opencv::imgproc;
use opencv::prelude::*;
use scan_algo::config::BoardSpec;
use scan_algo::geom::{Intrinsics, M3, Pose, V3, dot, mat_mul, mat_vec, normalize, rodrigues, sub};
use scan_algo::laser::YuvFrame;

use crate::board::make_board;

pub const W: usize = 1280;
pub const H: usize = 960;
/// Board image resolution, px per mm.
const BOARD_PX: i32 = 1600;
/// 30 fps.
pub const FRAME_NS: i64 = 33_333_333;
/// The grey of the block's top.
const BLOCK_GREY: f64 = 170.0;

pub fn truth_k() -> Intrinsics {
    Intrinsics { fx: 1000.0, fy: 1000.0, cx: 639.5, cy: 479.5, dist: [0.0; 5], width: W as f64, height: H as f64 }
}

/// The laser plane of the desktop prototype's saved calibration.
pub fn truth_plane() -> (V3, f64) {
    (normalize([0.8635, -0.2199, -0.4538]).unwrap(), -165.636)
}

pub fn spec() -> BoardSpec {
    BoardSpec::default()
}

/// Board→camera pose looking at the printed face of the board (its +Z points
/// away from the camera, as OpenCV defines it) at the board centre from `dist`
/// mm, tilted by (`ax`, `ay`) rad about the board axes and spun by `spin`
/// about the view axis; `off` moves the board centre off the view axis (mm,
/// camera x and y).
pub fn pose(dist: f64, ax: f64, ay: f64, spin: f64, off: [f64; 2]) -> Pose {
    let c = [spec().width_mm() / 2.0, spec().height_mm() / 2.0, 0.0];
    let r: M3 = mat_mul(
        &rodrigues([0.0, 0.0, spin]),
        &mat_mul(&rodrigues([ax, 0.0, 0.0]), &rodrigues([0.0, ay, 0.0])),
    );
    let t = sub([off[0], off[1], dist], mat_vec(&r, c));
    Pose { r, t }
}

/// A spread of viewpoints: distances, tilts about both board axes, spins.
pub fn viewpoints(n: usize) -> Vec<Pose> {
    (0..n)
        .map(|i| {
            let f = i as f64;
            pose(
                480.0 + 90.0 * (f * 0.7).sin(),
                0.45 * (f * 1.3).sin(),
                0.45 * (f * 0.9 + 1.0).cos(),
                0.6 * (f * 0.5).sin(),
                [25.0 * (f * 1.7).cos(), 20.0 * (f * 2.3).sin()],
            )
        })
        .collect()
}

fn inv3(m: &M3) -> M3 {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
}

/// A box standing on the board: its top, `height_mm` over the board (at
/// board z = −height, the camera's side), over `x` × `y` (board mm). Only
/// the top is drawn: it hides the board under it, and the laser crosses it.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub x: [f64; 2],
    pub y: [f64; 2],
    pub height_mm: f64,
}

impl Block {
    /// [`Block::hit`] for a camera at `c` (board frame) turned by `rt` (camera → board).
    fn hit_from(&self, k: &Intrinsics, rt: &M3, c: V3, u: f64, v: f64) -> Option<[f64; 2]> {
        let d = mat_vec(rt, [(u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0]);
        let s = (-self.height_mm - c[2]) / d[2];
        let (x, y) = (c[0] + s * d[0], c[1] + s * d[1]);
        (s > 0.0 && (self.x[0]..=self.x[1]).contains(&x) && (self.y[0]..=self.y[1]).contains(&y)).then_some([x, y])
    }

    /// Where the ray through pixel (`u`, `v`) meets the top: board x, y.
    fn hit(&self, k: &Intrinsics, pose: &Pose, u: f64, v: f64) -> Option<[f64; 2]> {
        let rt = scan_algo::geom::transpose(&pose.r);
        let c = mat_vec(&rt, [-pose.t[0], -pose.t[1], -pose.t[2]]);
        let d = mat_vec(&rt, [(u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0]);
        let s = (-self.height_mm - c[2]) / d[2];
        let (x, y) = (c[0] + s * d[0], c[1] + s * d[1]);
        (s > 0.0 && (self.x[0]..=self.x[1]).contains(&x) && (self.y[0]..=self.y[1]).contains(&y)).then_some([x, y])
    }
}

pub struct Renderer {
    board_img: Mat,
    block: Option<Block>,
}

impl Default for Renderer {
    fn default() -> Self {
        Renderer::new()
    }
}

impl Renderer {
    pub fn new() -> Renderer {
        let board = make_board(&spec()).unwrap();
        let mut board_img = Mat::default();
        board.generate_image(Size::new(BOARD_PX, BOARD_PX), &mut board_img, 0, 1).unwrap();
        Renderer { board_img, block: None }
    }

    /// The board with a block standing on it.
    pub fn with_block(block: Block) -> Renderer {
        Renderer { block: Some(block), ..Renderer::new() }
    }

    /// The board with ring markers stuck on it (id, centre in board mm);
    /// `hidden`: all of the board but the markers under something grey.
    pub fn with_rings(rings: &[(u32, [f64; 2])], hidden: bool) -> Renderer {
        use scan_algo::ring::{CodeTable, DOT_R, GAP_R, QUIET_R, RING_R};
        let mut r = Renderer::new();
        let (s, table) = (BOARD_PX as f64 / spec().width_mm(), CodeTable::builtin());
        let px = r.board_img.data_typed_mut::<u8>().unwrap();
        for (i, p) in px.iter_mut().enumerate() {
            let x = ((i as i32 % BOARD_PX) as f64 + 0.5) / s;
            let y = ((i as i32 / BOARD_PX) as f64 + 0.5) / s;
            if hidden {
                *p = 150;
            }
            for &(id, c) in rings {
                let (dx, dy) = (x - c[0], y - c[1]);
                let d = dx.hypot(dy);
                if d < QUIET_R {
                    let turn = dy.atan2(dx).rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU;
                    let bit = (turn * table.bits() as f64) as u32 % table.bits();
                    let ink = d < DOT_R || ((GAP_R..RING_R).contains(&d) && table.words()[id as usize] >> bit & 1 == 1);
                    *p = if ink { 25 } else { 235 };
                }
            }
        }
        r
    }

    /// YUV frame of the board at `pose`, with the laser stripe where the
    /// plane meets the board (and the block's top).
    pub fn render(&self, k: &Intrinsics, pose: &Pose, laser: Option<(V3, f64)>) -> Yuv {
        Yuv::from_rgb(&self.render_rgb(k, pose, laser), k.width as usize, k.height as usize)
    }

    /// The same frame as packed RGB, 3 bytes a pixel.
    pub fn render_rgb(&self, k: &Intrinsics, pose: &Pose, laser: Option<(V3, f64)>) -> Vec<u8> {
        let (w, hh) = (k.width as usize, k.height as usize);
        let s = BOARD_PX as f64 / spec().width_mm();
        let kk: M3 = [[k.fx, 0.0, k.cx], [0.0, k.fy, k.cy], [0.0, 0.0, 1.0]];
        let rt: M3 = [
            [pose.r[0][0], pose.r[0][1], pose.t[0]],
            [pose.r[1][0], pose.r[1][1], pose.t[1]],
            [pose.r[2][0], pose.r[2][1], pose.t[2]],
        ];
        let hb = mat_mul(&kk, &rt); // board mm → frame px
        let m = mat_mul(&hb, &[[1.0 / s, 0.0, 0.0], [0.0, 1.0 / s, 0.0], [0.0, 0.0, 1.0]]);
        let m_mat = Mat::from_slice_2d(&m).unwrap();
        let mut warped = Mat::default();
        imgproc::warp_perspective(
            &self.board_img,
            &mut warped,
            &m_mat,
            Size::new(w as i32, hh as i32),
            imgproc::INTER_LINEAR,
            core::BORDER_CONSTANT,
            Scalar::all(110.0),
        )
        .unwrap();
        let gray = warped.data_typed::<u8>().unwrap();
        let hinv = inv3(&hb);
        // laser ∩ board: n·(R·[x y 0] + t) = d  →  a·x + b·y = c; on the
        // block's top (z = −height) c gains height·n·R[:,2]
        let line = laser.map(|(n, d)| {
            let a = dot(n, [pose.r[0][0], pose.r[1][0], pose.r[2][0]]);
            let b = dot(n, [pose.r[0][1], pose.r[1][1], pose.r[2][1]]);
            let up = dot(n, [pose.r[0][2], pose.r[1][2], pose.r[2][2]]);
            (a, b, d - dot(n, pose.t), (a * a + b * b).sqrt(), up)
        });
        let mut rgb = vec![0u8; w * hh * 3];
        for y in 0..hh {
            for x in 0..w {
                let top = self.block.and_then(|b| b.hit(k, pose, x as f64, y as f64).map(|p| (p, b.height_mm)));
                let g = if top.is_some() { BLOCK_GREY } else { gray[y * w + x] as f64 };
                let mut px = [g, g, g];
                if let Some((a, b, c, ab, up)) = line {
                    // the point the pixel sees, in board mm, and how far the plane's line is from it
                    let seen = match top {
                        Some((p, height)) => Some((p, c + height * up)),
                        None => {
                            let q = mat_vec(&hinv, [x as f64, y as f64, 1.0]);
                            let p = [q[0] / q[2], q[1] / q[2]];
                            let on_board =
                                (0.0..=spec().width_mm()).contains(&p[0]) && (0.0..=spec().height_mm()).contains(&p[1]);
                            on_board.then_some((p, c))
                        }
                    };
                    if let Some((p, c)) = seen {
                        let dmm = (a * p[0] + b * p[1] - c).abs() / ab;
                        let kk = (-0.5 * (dmm / 0.45).powi(2)).exp();
                        let laser = [255.0, 40.0, 70.0];
                        for i in 0..3 {
                            px[i] = px[i] * (1.0 - 0.6 * kk) + laser[i] * kk;
                        }
                    }
                }
                for i in 0..3 {
                    rgb[(y * w + x) * 3 + i] = px[i].round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        rgb
    }
}

/// A rolling shutter: image row `y` of `H` is exposed for `exposure_ns`
/// from `skew_ns·(y + ½)/H` after the frame's timestamp (`scan_algo::rolling`);
/// `reversed`, the readout runs from the image's last row up instead (a
/// sensor mounted the other way up), `skew_ns·(H − y − ½)/H`.
#[derive(Clone, Copy, Debug)]
pub struct Shutter {
    pub exposure_ns: i64,
    pub skew_ns: i64,
    pub reversed: bool,
}

impl Shutter {
    /// Exposure samples per row: one a millisecond (a camera turning 30°/s
    /// moves the image ~0.5 px in one at f = 1000 px).
    fn samples(&self) -> usize {
        ((self.exposure_ns as f64 / 1e6).round() as usize).max(1)
    }

    /// Seconds after the timestamp of sample `j` of row `y`'s exposure.
    fn time_s(&self, y: usize, h: usize, j: usize) -> f64 {
        let n = self.samples();
        let row = if self.reversed { (h - 1 - y) as f64 } else { y as f64 };
        (self.skew_ns as f64 * (row + 0.5) / h as f64 + self.exposure_ns as f64 * (j as f64 + 0.5) / n as f64) * 1e-9
    }
}

/// What one pose of the camera needs to shade a pixel.
struct View {
    /// Frame px → board mm (homogeneous).
    hinv: M3,
    /// Camera → board, and the camera's centre in the board frame.
    rt: M3,
    c: V3,
    /// The laser's line on the board, as in `render_rgb`.
    line: Option<(f64, f64, f64, f64, f64)>,
}

impl View {
    fn new(k: &Intrinsics, pose: &Pose, laser: Option<(V3, f64)>) -> View {
        let kk: M3 = [[k.fx, 0.0, k.cx], [0.0, k.fy, k.cy], [0.0, 0.0, 1.0]];
        let rt3: M3 = [
            [pose.r[0][0], pose.r[0][1], pose.t[0]],
            [pose.r[1][0], pose.r[1][1], pose.t[1]],
            [pose.r[2][0], pose.r[2][1], pose.t[2]],
        ];
        let rt = scan_algo::geom::transpose(&pose.r);
        let line = laser.map(|(n, d)| {
            let a = dot(n, [pose.r[0][0], pose.r[1][0], pose.r[2][0]]);
            let b = dot(n, [pose.r[0][1], pose.r[1][1], pose.r[2][1]]);
            let up = dot(n, [pose.r[0][2], pose.r[1][2], pose.r[2][2]]);
            (a, b, d - dot(n, pose.t), (a * a + b * b).sqrt(), up)
        });
        View { hinv: inv3(&mat_mul(&kk, &rt3)), rt, c: mat_vec(&rt, [-pose.t[0], -pose.t[1], -pose.t[2]]), line }
    }
}

impl Renderer {
    /// The frame a rolling shutter takes of a moving camera: row `y` is the
    /// mean of its exposure's samples, each seen from `pose_at(s)`, `s` the
    /// sample's time in seconds after the frame's timestamp ([`Shutter`]).
    /// The board is sampled bilinearly as `render` warps it; the laser plane
    /// moves with the camera.
    pub fn render_moving(&self, k: &Intrinsics, pose_at: &(dyn Fn(f64) -> Pose + Sync), laser: Option<(V3, f64)>, sh: Shutter) -> Yuv {
        Yuv::from_rgb(&self.render_moving_rgb(k, pose_at, laser, sh), k.width as usize, k.height as usize)
    }

    /// [`Renderer::render_moving`] as packed RGB.
    pub fn render_moving_rgb(&self, k: &Intrinsics, pose_at: &(dyn Fn(f64) -> Pose + Sync), laser: Option<(V3, f64)>, sh: Shutter) -> Vec<u8> {
        let (w, hh) = (k.width as usize, k.height as usize);
        let mut rgb = vec![0u8; w * hh * 3];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let rows_per = hh.div_ceil(threads);
        let (board, block) = (self.board_img.data_typed::<u8>().unwrap(), self.block);
        std::thread::scope(|scope| {
            for (i, chunk) in rgb.chunks_mut(rows_per * w * 3).enumerate() {
                scope.spawn(move || {
                    let n = sh.samples();
                    let mut acc = vec![[0.0f64; 3]; w];
                    for (r, row) in chunk.chunks_mut(w * 3).enumerate() {
                        let y = i * rows_per + r;
                        acc.iter_mut().for_each(|a| *a = [0.0; 3]);
                        for j in 0..n {
                            let view = View::new(k, &pose_at(sh.time_s(y, hh, j)), laser);
                            for (x, a) in acc.iter_mut().enumerate() {
                                let px = shade(board, block, k, &view, x as f64, y as f64);
                                for c in 0..3 {
                                    a[c] += px[c];
                                }
                            }
                        }
                        for (x, a) in acc.iter().enumerate() {
                            for c in 0..3 {
                                row[x * 3 + c] = (a[c] / n as f64).round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                });
            }
        });
        rgb
    }
}

/// One pixel seen from one pose: what `render_rgb` draws there (`board`: the
/// board image's pixels).
fn shade(board: &[u8], block: Option<Block>, k: &Intrinsics, v: &View, x: f64, y: f64) -> [f64; 3] {
    let s = BOARD_PX as f64 / spec().width_mm();
    let top = block.and_then(|b| b.hit_from(k, &v.rt, v.c, x, y).map(|p| (p, b.height_mm)));
    let q = mat_vec(&v.hinv, [x, y, 1.0]);
    let p = [q[0] / q[2], q[1] / q[2]];
    let g = match top {
        Some(_) => BLOCK_GREY,
        None => board_at(board, s * p[0], s * p[1]),
    };
    let mut px = [g, g, g];
    if let Some((a, b, c, ab, up)) = v.line {
        let seen = match top {
            Some((p, height)) => Some((p, c + height * up)),
            None => {
                let on_board = (0.0..=spec().width_mm()).contains(&p[0]) && (0.0..=spec().height_mm()).contains(&p[1]);
                on_board.then_some((p, c))
            }
        };
        if let Some((p, c)) = seen {
            let dmm = (a * p[0] + b * p[1] - c).abs() / ab;
            if dmm < 4.0 {
                let kk = (-0.5 * (dmm / 0.45).powi(2)).exp();
                let laser = [255.0, 40.0, 70.0];
                for i in 0..3 {
                    px[i] = px[i] * (1.0 - 0.6 * kk) + laser[i] * kk;
                }
            }
        }
    }
    px
}

/// The board image at (`u`, `v`) (its pixels, centres at whole numbers),
/// bilinear; outside it the grey `render` fills in.
fn board_at(img: &[u8], u: f64, v: f64) -> f64 {
    let n = BOARD_PX as usize;
    if !(u >= 0.0 && v >= 0.0 && u <= (n - 1) as f64 && v <= (n - 1) as f64) {
        return 110.0;
    }
    let (x0, y0) = (u.floor() as usize, v.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(n - 1), (y0 + 1).min(n - 1));
    let (fx, fy) = (u - x0 as f64, v - y0 as f64);
    let at = |x: usize, y: usize| img[y * n + x] as f64;
    (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy) + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy
}

/// Camera-ISP-like YUV 4:2:0 (JFIF matrix, 2x2-averaged chroma).
pub struct Yuv {
    pub w: usize,
    pub h: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

impl Yuv {
    pub fn from_rgb(rgb: &[u8], w: usize, h: usize) -> Yuv {
        let (cw, ch) = (w / 2, h / 2);
        let mut y = vec![0u8; w * h];
        let mut uf = vec![0f64; cw * ch];
        let mut vf = vec![0f64; cw * ch];
        for yy in 0..h {
            for xx in 0..w {
                let i = (yy * w + xx) * 3;
                let (r, g, b) = (rgb[i] as f64, rgb[i + 1] as f64, rgb[i + 2] as f64);
                y[yy * w + xx] = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, 255.0) as u8;
                let ci = (yy / 2) * cw + xx / 2;
                uf[ci] += 0.25 * (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b);
                vf[ci] += 0.25 * (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b);
            }
        }
        let q = |c: &f64| c.round().clamp(0.0, 255.0) as u8;
        Yuv { w, h, y, u: uf.iter().map(q).collect(), v: vf.iter().map(q).collect() }
    }

    pub fn frame(&self) -> YuvFrame<'_> {
        YuvFrame {
            width: self.w,
            height: self.h,
            y: &self.y,
            y_stride: self.w,
            u: &self.u,
            v: &self.v,
            uv_stride: self.w / 2,
            uv_pixel_stride: 1,
        }
    }
}
