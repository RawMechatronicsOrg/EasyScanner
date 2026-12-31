//! The engine's pictures as a film for the phone: how a picture, what of it is covered and how far it is lie in one frame ([`Pack`]), and the card's encoder, which gives
//! each back at once ([`Encoder`]).

use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use bevy::math::{Mat3, Quat, Vec3};
use faf_cloud::Lens;

use crate::h264;

/// So many pixels a picture has, in whatever shape the phone's screen asks for, and no more in one row than any phone's decoder takes.
pub const PIXELS: f32 = 1_250_000.0;
pub const WIDEST: usize = 1920;
/// The parts below it are so many times smaller.
pub const THIRD: usize = 3;
/// So near, m, is white in the part that says how far it is.
pub const NEAREST: f32 = 0.25;
/// Blocks of the small parts in which holes are filled.
const TILE: usize = 8;
/// In pixels of the small parts: holes up to twice so wide are closed, specks up to twice so wide are left out, and over so much an edge is made soft, twice.
const CLOSED: usize = 4;
const SPECK: usize = 2;
const SOFT: usize = 3;
/// What is newly covered comes in over so long, s, and what is covered no longer goes in the same time.
const COMES_S: f32 = 0.5;
/// Threads that lay a picture out: it takes two or three milliseconds, four times that with one.
const HANDS: usize = 4;

/// From where a picture is drawn: camera (x right, y down, z ahead) to room, the place, m, and the lens.
#[derive(Clone, Copy, Debug)]
pub struct From {
    pub turn: Quat,
    pub place: Vec3,
    pub lens: Lens,
}

/// One picture and what is known of it, as NV12: above the colours, below, each a third as wide and as high, how much is covered and how far it is.
pub struct Pack {
    pub w: usize,
    pub h: usize,
    pub nv12: Vec<u8>,
    cover: Vec<f32>,
    near: Vec<f32>,
    tone: Vec<[f32; 3]>,
    /// How much of the picture before was shown as covered, and from where that was drawn.
    was: Vec<f32>,
    was_from: Option<From>,
    spare: Vec<f32>,
}

/// As a film of full HD has it: BT.709, 16 to 235.
fn yuv([r, g, b]: [f32; 3]) -> [f32; 3] {
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    [16.0 + y * (219.0 / 255.0), 128.0 + (b - y) * (224.0 / 255.0 / 1.8556), 128.0 + (r - y) * (224.0 / 255.0 / 1.5748)]
}

impl Pack {
    /// Of a picture `w` by `h`, both multiples of 48.
    pub fn new(w: usize, h: usize) -> Pack {
        assert!(w.is_multiple_of(48) && h.is_multiple_of(48), "{w} x {h}");
        let small = w / THIRD * (h / THIRD);
        Pack { w, h, nv12: vec![128; w * (h + h / THIRD) * 3 / 2], cover: vec![0.0; small], near: vec![0.0; small], tone: vec![[0.0; 3]; small], was: vec![0.0; small], was_from: None, spare: vec![0.0; small] }
    }

    /// The film's height.
    pub fn all(&self) -> usize {
        self.h + self.h / THIRD
    }

    /// `rgba`, not multiplied by its cover, and `depth`, m, 0 where nothing is, as the engine gives them, drawn `from` there, `dt` s after the one before.
    pub fn lay(&mut self, rgba: &[u8], depth: &[f32], from: From, dt: f32) {
        let (w, h, sw, sh) = (self.w, self.h, self.w / THIRD, self.h / THIRD);
        // the small parts first: the mean of what is covered in each nine pixels
        let rows = sh.div_ceil(HANDS);
        std::thread::scope(|s| {
            for (i, ((cover, near), tone)) in self.cover.chunks_mut(rows * sw).zip(self.near.chunks_mut(rows * sw)).zip(self.tone.chunks_mut(rows * sw)).enumerate() {
                s.spawn(move || {
                    for (k, ((cover, near), tone)) in cover.iter_mut().zip(near).zip(tone).enumerate() {
                        let (y, x) = ((i * rows + k / sw) * THIRD, k % sw * THIRD);
                        let (mut a, mut n, mut c, mut m) = (0.0, 0.0f32, [0.0; 3], 0.0f32);
                        for at in (y..y + THIRD).flat_map(|y| (y * w + x)..(y * w + x + THIRD)) {
                            let p = &rgba[4 * at..4 * at + 4];
                            let v = f32::from(p[3]);
                            a += v;
                            for (c, p) in c.iter_mut().zip(p) {
                                *c += v * f32::from(*p);
                            }
                            if depth[at] > 0.0 {
                                n += NEAREST / depth[at];
                                m += 1.0;
                            }
                        }
                        *cover = a / (255.0 * (THIRD * THIRD) as f32);
                        *near = if m > 0.0 { n / m } else { 0.0 };
                        *tone = if a > 0.0 { c.map(|c| c / a) } else { [0.0; 3] };
                    }
                });
            }
        });
        fill(&mut self.near, &mut self.tone, &self.cover, sw, sh);
        for (wide, most) in [(CLOSED, true), (CLOSED + SPECK, false), (SPECK, true)] {
            spread(&mut self.cover, &mut self.spare, sw, wide, |a, b| if most { a.max(b) } else { a.min(b) });
        }
        for _ in 0..2 {
            soften(&mut self.cover, &mut self.spare, sw, SOFT);
        }
        self.come_in(from, dt);
        let (cover, near, tone) = (&self.cover, &self.near, &self.tone);
        let (luma, chroma) = self.nv12.split_at_mut(w * (h + sh));
        let rows = (h / 2).div_ceil(HANDS);
        std::thread::scope(|s| {
            for (i, (luma, chroma)) in luma[..w * h].chunks_mut(2 * rows * w).zip(chroma[..w * h / 2].chunks_mut(rows * w)).enumerate() {
                s.spawn(move || {
                    // what is not covered takes the colour of what is about it: where the phone lets the edge fade there is no black in it
                    let at = |y: usize, x: usize| {
                        let p = &rgba[4 * (y * w + x)..4 * (y * w + x) + 4];
                        let (a, under) = (f32::from(p[3]) / 255.0, tone[y / THIRD * sw + x / THIRD]);
                        yuv([0, 1, 2].map(|c| a * f32::from(p[c]) + (1.0 - a) * under[c]))
                    };
                    for (r, (two, uv)) in luma.chunks_mut(2 * w).zip(chroma.chunks_mut(w)).enumerate() {
                        let y = 2 * (i * rows + r);
                        let (first, second) = two.split_at_mut(w);
                        for x in (0..w).step_by(2) {
                            let four = [at(y, x), at(y, x + 1), at(y + 1, x), at(y + 1, x + 1)];
                            (first[x], first[x + 1], second[x], second[x + 1]) = ((four[0][0] + 0.5) as u8, (four[1][0] + 0.5) as u8, (four[2][0] + 0.5) as u8, (four[3][0] + 0.5) as u8);
                            uv[x] = (four.iter().map(|v| v[1]).sum::<f32>() / 4.0 + 0.5) as u8;
                            uv[x + 1] = (four.iter().map(|v| v[2]).sum::<f32>() / 4.0 + 0.5) as u8;
                        }
                    }
                });
            }
        });
        for (row, (cover, near)) in luma[w * h..].chunks_mut(w).zip(cover.chunks(sw).zip(near.chunks(sw))) {
            for (to, v) in row.iter_mut().zip(cover.iter().chain(near)) {
                *to = (16.0 + 219.0 * v.clamp(0.0, 1.0) + 0.5) as u8;
            }
        }
    }
}

impl Pack {
    /// What is newly covered is so by little and little: held against the same place of the room in the picture before.
    fn come_in(&mut self, from: From, dt: f32) {
        let (w, h) = (self.w / THIRD, self.h / THIRD);
        if let Some(was) = self.was_from {
            let step = dt / COMES_S;
            let small = |l: Lens| {
                let k = 1.0 / THIRD as f32;
                (l.fx * k, l.fy * k, (l.cx + 0.5) * k - 0.5, (l.cy + 0.5) * k - 0.5)
            };
            let ((fx, fy, cx, cy), (gx, gy, dx, dy)) = (small(from.lens), small(was.lens));
            let back = was.turn.inverse();
            let (turn, by) = (Mat3::from_quat(back * from.turn), back * (from.place - was.place));
            let (near, before) = (&self.near, &self.was);
            let rows = h.div_ceil(HANDS);
            std::thread::scope(|s| {
                for (i, part) in self.cover.chunks_mut(rows * w).enumerate() {
                    s.spawn(move || {
                        for (k, c) in part.iter_mut().enumerate() {
                            let (y, x) = (i * rows + k / w, k % w);
                            let n = near[y * w + x] / NEAREST;
                            // the place over its distance: what is far away only turns
                            let p = turn * Vec3::new((x as f32 - cx) / fx, (y as f32 - cy) / fy, 1.0) + by * n;
                            let (u, v) = (p.x / p.z * gx + dx + 0.5, p.y / p.z * gy + dy + 0.5);
                            if p.z > 0.05 && u >= 0.0 && v >= 0.0 && u < w as f32 && v < h as f32 {
                                let b = before[v as usize * w + u as usize];
                                *c = c.clamp(b - step, b + step);
                            }
                        }
                    });
                }
            });
        }
        self.was.copy_from_slice(&self.cover);
        self.was_from = Some(from);
    }
}

/// Each place takes the most, or the least, of what lies within `wide` of it, across and down.
fn spread(of: &mut Vec<f32>, spare: &mut Vec<f32>, w: usize, wide: usize, pick: impl Fn(f32, f32) -> f32 + Copy + Send + Sync) {
    slide(of, spare, w, wide, |to, from| to.iter_mut().zip(from).for_each(|(a, b)| *a = pick(*a, *b)), |_| {});
}

/// The mean of what lies within `wide` of each place, across and down.
fn soften(of: &mut Vec<f32>, spare: &mut Vec<f32>, w: usize, wide: usize) {
    let part = 1.0 / (2 * wide + 1) as f32;
    slide(of, spare, w, wide, |to, from| to.iter_mut().zip(from).for_each(|(a, b)| *a += *b), move |to| to.iter_mut().for_each(|a| *a *= part));
}

/// `with` over the rows, and then over the columns, of what lies up to `wide` to either side; over the picture's end its last place goes on.
fn slide(of: &mut Vec<f32>, spare: &mut Vec<f32>, w: usize, wide: usize, with: impl Fn(&mut [f32], &[f32]) + Copy + Send, end: impl Fn(&mut [f32]) + Copy + Send) {
    let h = of.len() / w;
    let rows = h.div_ceil(HANDS);
    let from = &*of;
    std::thread::scope(|s| {
        for (i, part) in spare.chunks_mut(rows * w).enumerate() {
            s.spawn(move || {
                let mut long = vec![0.0; w + 2 * wide];
                for (r, to) in part.chunks_mut(w).enumerate() {
                    let row = &from[(i * rows + r) * w..][..w];
                    long[..wide].fill(row[0]);
                    long[wide..wide + w].copy_from_slice(row);
                    long[wide + w..].fill(row[w - 1]);
                    to.copy_from_slice(&long[..w]);
                    for k in 1..=2 * wide {
                        with(to, &long[k..k + w]);
                    }
                    end(to);
                }
            });
        }
    });
    let from = &*spare;
    std::thread::scope(|s| {
        for (i, part) in of.chunks_mut(rows * w).enumerate() {
            s.spawn(move || {
                for (r, to) in part.chunks_mut(w).enumerate() {
                    let y = (i * rows + r) as isize;
                    let row = |k: isize| &from[(y + k).clamp(0, h as isize - 1) as usize * w..][..w];
                    to.copy_from_slice(row(-(wide as isize)));
                    for k in 1 - wide as isize..=wide as isize {
                        with(to, row(k));
                    }
                    end(to);
                }
            });
        }
    });
}

/// How far it is and what colour it has where nothing is covered: as what lies about it, so that both go on over an edge. In tiles, outwards from those that have some.
fn fill(near: &mut [f32], tone: &mut [[f32; 3]], cover: &[f32], w: usize, h: usize) {
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let mut tiles = vec![([0.0f32; 4], 0.0f32); tw * th];
    for (i, a) in cover.iter().enumerate().filter(|(_, a)| **a > 0.0) {
        let (v, n) = &mut tiles[i / w / TILE * tw + i % w / TILE];
        for (v, x) in v.iter_mut().zip([near[i], tone[i][0], tone[i][1], tone[i][2]]) {
            *v += a * x;
        }
        *n += a;
    }
    for (v, n) in tiles.iter_mut().filter(|t| t.1 > 0.0) {
        *v = v.map(|v| v / *n);
        *n = 1.0;
    }
    while tiles.iter().any(|t| t.1 == 0.0) {
        let was = tiles.clone();
        let mut some = false;
        for i in (0..tiles.len()).filter(|i| was[*i].1 == 0.0) {
            let (y, x) = (i / tw, i % tw);
            let about = [(y > 0).then(|| i - tw), (y + 1 < th).then_some(i + tw), (x > 0).then(|| i - 1), (x + 1 < tw).then_some(i + 1)];
            let (mut v, mut n) = ([0.0; 4], 0.0);
            for t in about.into_iter().flatten().map(|j| was[j]).filter(|t| t.1 > 0.0) {
                v.iter_mut().zip(t.0).for_each(|(v, x)| *v += x);
                n += 1.0;
            }
            if n > 0.0 {
                tiles[i] = (v.map(|v| v / n), 1.0);
                some = true;
            }
        }
        if !some {
            return; // nothing is covered at all
        }
    }
    // from one tile's middle to the next without a step
    let between = |v: usize, most: usize| {
        let at = ((v as f32 + 0.5) / TILE as f32 - 0.5).clamp(0.0, (most - 1) as f32);
        (at as usize, (at as usize + 1).min(most - 1), at.fract())
    };
    for (i, _) in cover.iter().enumerate().filter(|(_, a)| **a == 0.0) {
        let ((y0, y1, y), (x0, x1, x)) = (between(i / w, th), between(i % w, tw));
        let t = |y: usize, x: usize| tiles[y * tw + x].0;
        let [n, r, g, b]: [f32; 4] = std::array::from_fn(|k| (t(y0, x0)[k] * (1.0 - x) + t(y0, x1)[k] * x) * (1.0 - y) + (t(y1, x0)[k] * (1.0 - x) + t(y1, x1)[k] * x) * y);
        (near[i], tone[i]) = (n, [r, g, b]);
    }
}

/// `ffmpeg` with the card's encoder: raw pictures into its input, H.264 out of its output, each as soon as it is there.
pub struct Encoder {
    child: Child,
    to: ChildStdin,
}

/// What comes out of it.
pub struct Units {
    from: ChildStdout,
    begun: bool,
    /// Those that came last, Annex B.
    sets: Vec<u8>,
}

/// One picture: whether it can be shown by itself, and its bytes, Annex B, a key one with its parameter sets.
pub struct Unit {
    pub key: bool,
    pub data: Vec<u8>,
}

impl Encoder {
    /// For pictures `w` by `h`, at `kbit` kbit a second and no more; a key picture once every `every` of them.
    pub fn start(ffmpeg: &Path, w: usize, h: usize, kbit: usize, every: usize) -> io::Result<(Encoder, Units)> {
        let mut c = Command::new(ffmpeg);
        c.args(["-nostdin", "-hide_banner", "-loglevel", "warning", "-protocol_whitelist", "pipe", "-f", "rawvideo", "-pix_fmt", "nv12", "-s", &format!("{w}x{h}"), "-r", "30", "-i", "pipe:0"]);
        c.args(["-fps_mode", "passthrough", "-c:v", "h264_nvenc", "-gpu", "0", "-preset", "p3", "-tune", "ull", "-zerolatency", "1", "-delay", "0", "-profile:v", "high", "-bf", "0", "-forced-idr", "1"]);
        c.args(["-rc", "vbr", "-b:v", &format!("{kbit}k"), "-maxrate", &format!("{kbit}k"), "-bufsize", &format!("{}k", kbit / 6), "-g", &every.to_string()]);
        c.args(["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]);
        c.args(["-f", "flv", "-flvflags", "no_duration_filesize", "-flush_packets", "1", "pipe:1"]);
        c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit());
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000 | 0x0000_4000); // no console of its own, and below the scan
        let mut child = c.spawn().map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", ffmpeg.display())))?;
        let (to, from) = (child.stdin.take().expect("piped"), child.stdout.take().expect("piped"));
        Ok((Encoder { child, to }, Units { from, begun: false, sets: Vec::new() }))
    }

    pub fn put(&mut self, picture: &[u8]) -> io::Result<()> {
        self.to.write_all(picture)
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Units {
    /// The next picture; an error when there is none more.
    pub fn picture(&mut self) -> io::Result<Unit> {
        let wrong = |why: &str| io::Error::new(io::ErrorKind::InvalidData, format!("the encoder's output: {why}"));
        if !std::mem::replace(&mut self.begun, true) {
            self.take(9 + 4)?; // FLV's own head
        }
        loop {
            // a tag: what it is of, its length, its time; and behind it its length once more
            let head = self.take(11)?;
            let b = self.take(u32::from_be_bytes([0, head[1], head[2], head[3]]) as usize)?;
            self.take(4)?;
            // of a film in H.264: whether it is a key picture, whether it brings parameter sets or a picture, how much later that is shown
            let (9, [kind, what, _, _, _, rest @ ..]) = (head[0], &b[..]) else { continue };
            if kind & 15 != 7 {
                return Err(wrong("not H.264"));
            }
            match what {
                0 => self.sets = h264::parameter_sets(rest).ok_or_else(|| wrong("parameter sets that cannot be read"))?,
                1 => {
                    let (key, units) = (kind >> 4 == 1, h264::annex_b(rest).ok_or_else(|| wrong("a unit that breaks off"))?);
                    return Ok(Unit { key, data: if key { [&self.sets[..], &units].concat() } else { units } });
                }
                _ => {}
            }
        }
    }

    fn take(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let mut b = vec![0; n];
        self.from.read_exact(&mut b)?;
        Ok(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lens(w: usize, h: usize) -> Lens {
        Lens { width: w as u32, height: h as u32, fx: w as f32, fy: w as f32, cx: w as f32 / 2.0 - 0.5, cy: h as f32 / 2.0 - 0.5 }
    }

    fn at(w: usize, h: usize) -> From {
        From { turn: Quat::IDENTITY, place: Vec3::ZERO, lens: lens(w, h) }
    }

    /// A red wall half a metre away, there where `there` says.
    fn wall(w: usize, h: usize, there: impl Fn(usize, usize) -> bool) -> (Vec<u8>, Vec<f32>) {
        let (mut rgba, mut depth) = (vec![0u8; w * h * 4], vec![0.0; w * h]);
        for i in (0..w * h).filter(|i| there(i % w, i / w)) {
            rgba[4 * i..4 * i + 4].copy_from_slice(&[255, 0, 0, 255]);
            depth[i] = 0.5;
        }
        (rgba, depth)
    }

    #[test]
    fn a_picture_its_cover_and_how_far_it_is_lie_in_one_frame() {
        let (w, h) = (192, 96);
        let (rgba, depth) = wall(w, h, |x, _| x < w / 2);
        let mut p = Pack::new(w, h);
        p.lay(&rgba, &depth, at(w, h), 0.03);
        assert_eq!((p.all(), p.nv12.len()), (128, 192 * 128 * 3 / 2));
        let (luma, chroma) = p.nv12.split_at(192 * 128);
        // red in BT.709: 63, 102, 240; and it goes on over the edge, where nothing is
        for x in [0, 80, 95, 96, 180] {
            assert_eq!((luma[10 * w + x], chroma[5 * w + x / 2 * 2], chroma[5 * w + x / 2 * 2 + 1]), (63, 102, 240), "{x}");
        }
        // below: how much is covered, 16 to 235, soft at its edge, and how far, half of what a quarter of a metre would be; beside them nothing
        let row = &luma[(h + 16) * w..(h + 17) * w];
        assert_eq!((row[0], row[25], row[38], row[63]), (235, 235, 16, 16));
        assert!((100..150).contains(&row[31]) && row[..64].is_sorted_by(|a, b| a >= b), "{:?}", &row[20..44]);
        assert!(row[64..128].iter().all(|v| *v == 126), "{:?}", &row[64..128]);
        assert!(row[128..].iter().all(|v| *v == 128) && chroma[w * h / 2..].iter().all(|v| *v == 128));
        // nothing at all is nothing, and no number that is none
        let mut p = Pack::new(w, h);
        p.lay(&vec![0; w * h * 4], &vec![0.0; w * h], at(w, h), 0.03);
        assert!(p.nv12[(h + 8) * w..(h + 8) * w + 64].iter().all(|v| *v == 16));
    }

    #[test]
    fn small_holes_are_closed_and_specks_left_out() {
        let (w, h) = (384, 192);
        let hole = |x: usize, y: usize, at: usize, wide: usize| x.abs_diff(at) < wide / 2 && y.abs_diff(96) < wide / 2;
        // a wall on the left with a hole of 18 px and one of 60, and on the right a speck of 9 px
        let (rgba, depth) = wall(w, h, |x, y| x < 250 && !hole(x, y, 60, 18) && !hole(x, y, 160, 60) || hole(x, y, 330, 9));
        let mut p = Pack::new(w, h);
        p.lay(&rgba, &depth, at(w, h), 0.03);
        let cover = |x: usize| p.nv12[(h + 32) * w + x / 3];
        assert_eq!((cover(60), cover(160), cover(330)), (235, 16, 16));
        assert_eq!(cover(20), 235);
    }

    #[test]
    fn what_is_new_comes_in_by_little_and_little_where_it_lies_in_the_room() {
        let (w, h) = (384, 192);
        let (rgba, depth) = wall(w, h, |x, _| x < w / 2);
        let mut p = Pack::new(w, h);
        let cover = |p: &Pack, x: usize| p.nv12[(h + 32) * w + x / 3];
        p.lay(&rgba, &depth, at(w, h), 0.03);
        assert_eq!((cover(&p, 100), cover(&p, 300)), (235, 16));
        // the whole wall is there now
        let (all, far) = wall(w, h, |_, _| true);
        let mut seen = Vec::new();
        for _ in 0..12 {
            p.lay(&all, &far, at(w, h), 0.05);
            seen.push(cover(&p, 300));
            assert_eq!(cover(&p, 100), 235);
        }
        assert!(seen[0] < 45 && seen[4] < 135 && seen[11] == 235 && seen.is_sorted(), "{seen:?}");
        // the camera goes 12.5 cm to the right: at half a metre that is a quarter of its picture, and what was there before is there at once
        let mut p = Pack::new(w, h);
        p.lay(&rgba, &depth, at(w, h), 0.03);
        let (rgba, depth) = wall(w, h, |x, _| x < w / 4);
        p.lay(&rgba, &depth, From { place: Vec3::X * 0.125, ..at(w, h) }, 0.03);
        assert_eq!((cover(&p, 60), cover(&p, 140)), (235, 16));
    }
}
