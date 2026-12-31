//! The engine's pictures as a film for the phone: how a picture, what of it is covered and how far it is lie in one frame ([`Pack`]), and the card's encoder, which gives
//! each back at once ([`Encoder`]).

use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::h264;

/// The picture's width, px. Of the phone's own picture it shows a little more on every side ([`crate::eye`]).
pub const WIDE: usize = 1152;
/// The parts below it are so many times smaller.
pub const THIRD: usize = 3;
/// So near, m, is white in the part that says how far it is.
pub const NEAREST: f32 = 0.25;
/// Blocks of the small parts in which holes are filled.
const TILE: usize = 8;
/// Threads that lay a picture out: it takes two or three milliseconds, four times that with one.
const HANDS: usize = 4;

/// One picture and what is known of it, as NV12: above the colours, below, each a third as wide and as high, how much is covered and how far it is.
pub struct Pack {
    pub w: usize,
    pub h: usize,
    pub nv12: Vec<u8>,
    cover: Vec<f32>,
    near: Vec<f32>,
    tone: Vec<[f32; 3]>,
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
        Pack { w, h, nv12: vec![128; w * (h + h / THIRD) * 3 / 2], cover: vec![0.0; small], near: vec![0.0; small], tone: vec![[0.0; 3]; small] }
    }

    /// The film's height.
    pub fn all(&self) -> usize {
        self.h + self.h / THIRD
    }

    /// `rgba`, not multiplied by its cover, and `depth`, m, 0 where nothing is, as the engine gives them.
    pub fn lay(&mut self, rgba: &[u8], depth: &[f32]) {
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
    for (i, _) in cover.iter().enumerate().filter(|(_, a)| **a == 0.0) {
        let [n, r, g, b] = tiles[i / w / TILE * tw + i % w / TILE].0;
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

    #[test]
    fn a_picture_its_cover_and_how_far_it_is_lie_in_one_frame() {
        let (w, h) = (96, 48);
        let (mut rgba, mut depth) = (vec![0u8; w * h * 4], vec![0.0; w * h]);
        // the left half is there, red, half a metre away
        for i in (0..w * h).filter(|i| i % w < w / 2) {
            rgba[4 * i..4 * i + 4].copy_from_slice(&[255, 0, 0, 255]);
            depth[i] = 0.5;
        }
        let mut p = Pack::new(w, h);
        p.lay(&rgba, &depth);
        assert_eq!((p.all(), p.nv12.len()), (64, 96 * 64 * 3 / 2));
        let (luma, chroma) = p.nv12.split_at(96 * 64);
        // red in BT.709: 63, 102, 240; and it goes on over the edge, where nothing is
        for x in [0, 40, 47, 48, 90] {
            assert_eq!((luma[10 * w + x], chroma[5 * w + x / 2 * 2], chroma[5 * w + x / 2 * 2 + 1]), (63, 102, 240), "{x}");
        }
        // below: how much is covered, 16 to 235, and how far, half of what a quarter of a metre would be; beside them nothing
        let row = &luma[(h + 8) * w..(h + 9) * w];
        assert_eq!((row[0], row[15], row[16], row[31]), (235, 235, 16, 16));
        assert!(row[32..64].iter().all(|v| *v == 126), "{:?}", &row[32..64]);
        assert!(row[64..].iter().all(|v| *v == 128) && chroma[w * h / 2..].iter().all(|v| *v == 128));
        // nothing at all is nothing, and no number that is none
        p.lay(&vec![0; w * h * 4], &vec![0.0; w * h]);
        assert!(p.nv12[(h + 8) * w..(h + 8) * w + 64].iter().all(|v| *v == 16));
    }

    #[test]
    fn the_mean_of_nine_says_how_much_is_covered() {
        let mut rgba = vec![0u8; 48 * 48 * 4];
        for (i, a) in [255, 255, 255, 128].into_iter().enumerate() {
            rgba[4 * i + 3] = a;
            rgba[4 * i] = 200;
        }
        let mut p = Pack::new(48, 48);
        p.lay(&rgba, &vec![1.0; 48 * 48]);
        let at = |x: usize| p.nv12[48 * 48 + x];
        assert_eq!((at(0), at(1), at(2)), ((16.0 + 219.0 * 3.0 / 9.0 + 0.5) as u8, (16.0 + 219.0 * 128.0 / 255.0 / 9.0 + 0.5) as u8, 16));
    }
}
