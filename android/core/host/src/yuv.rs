//! Frames as the engine takes them, and the two ways a replay gets them:
//!
//! - [`I420`]: planar YUV 4:2:0, rows packed, the engine's input as a
//!   [`YuvFrame`] with `uv_pixel_stride` 1. The camera's YUV, which the
//!   engine is made for, is full-range BT.601 (JFIF); [`to_camera`] turns a
//!   decoded film frame of another range or matrix into it.
//! - Raw frames, `yuv_NNNN.bin` (`docs/CAPTURE.md`, "Raw frames"): the frames
//!   exactly as the engine got them, [`Clips`] to read them and
//!   [`ClipWriter`] to write them.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use easyscanner_engine::YuvFrame;
use serde_json::Value;

/// A frame in planar YUV 4:2:0: `y` is `w` × `h`, `u` and `v` each
/// `w/2` × `h/2`, rows packed.
#[derive(Clone, Debug, PartialEq)]
pub struct I420 {
    pub w: usize,
    pub h: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

impl I420 {
    /// The planes' length for a `w` × `h` frame.
    pub fn bytes(w: usize, h: usize) -> usize {
        w * h + 2 * (w / 2) * (h / 2)
    }

    /// A frame from its planes one after the other (Y, U, V).
    pub fn from_planes(w: usize, h: usize, b: &[u8]) -> Option<I420> {
        let (ny, nc) = (w * h, (w / 2) * (h / 2));
        (b.len() == ny + 2 * nc && w % 2 == 0 && h % 2 == 0).then(|| I420 {
            w,
            h,
            y: b[..ny].to_vec(),
            u: b[ny..ny + nc].to_vec(),
            v: b[ny + nc..].to_vec(),
        })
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

// ── colour ──────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Range {
    /// 0–255 (JFIF, `pc`).
    Full,
    /// Y 16–235, chroma 16–240 (`tv`).
    Limited,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
}

impl Matrix {
    /// Kr, Kb.
    fn k(self) -> (f32, f32) {
        match self {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020 => (0.2627, 0.0593),
        }
    }
}

/// How a frame's YUV encodes its colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Colour {
    pub range: Range,
    pub matrix: Matrix,
}

impl Colour {
    /// The camera's YUV, the engine's input: full-range BT.601.
    pub const CAMERA: Colour = Colour { range: Range::Full, matrix: Matrix::Bt601 };
    /// What a film is taken to be when nothing says otherwise.
    pub const FILM_DEFAULT: Colour = Colour { range: Range::Limited, matrix: Matrix::Bt709 };

    /// A range by FFmpeg's (`pc`, `tv`) or the capture's name (`full`, `limited`).
    pub fn range_named(s: &str) -> Option<Range> {
        match s {
            "pc" | "full" | "jpeg" => Some(Range::Full),
            "tv" | "limited" | "mpeg" => Some(Range::Limited),
            _ => None,
        }
    }

    /// A matrix by FFmpeg's (`bt709`, `bt470bg`, `smpte170m`, `bt2020nc`, …)
    /// or the capture's name (`bt601`, `bt709`, `bt2020`).
    pub fn matrix_named(s: &str) -> Option<Matrix> {
        match s {
            "bt601" | "bt470bg" | "smpte170m" | "fcc" => Some(Matrix::Bt601),
            "bt709" => Some(Matrix::Bt709),
            "bt2020" | "bt2020nc" | "bt2020c" => Some(Matrix::Bt2020),
            _ => None,
        }
    }
}

/// Turn `f` from `from` into the camera's full-range BT.601, in place: a
/// linear map of each pixel's Y'CbCr (its block's chroma) to the camera's,
/// through R'G'B' that is never clipped, so a colour outside the RGB cube
/// (as a lossy film makes at a stripe's edge) keeps its luma and chroma;
/// the block's chroma from the mean of its four pixels, as a camera
/// subsamples. Values are clamped only where they are quantised to 8 bits.
/// A frame already in the camera's colours is left as it is.
pub fn to_camera(f: &mut I420, from: Colour) {
    if from == Colour::CAMERA {
        return;
    }
    let (kr, kb) = from.matrix.k();
    let kg = 1.0 - kr - kb;
    // normalised Y' in 0..1 and chroma in −0.5..0.5
    let (y_off, y_scale, c_scale) = match from.range {
        Range::Full => (0.0, 1.0 / 255.0, 1.0 / 255.0),
        Range::Limited => (16.0, 1.0 / 219.0, 1.0 / 224.0),
    };
    let (dkr, dkb) = Matrix::Bt601.k();
    let dkg = 1.0 - dkr - dkb;
    let q = |x: f32| x.round().clamp(0.0, 255.0) as u8;
    let (w, cw) = (f.w, f.w / 2);
    for cy in 0..f.h / 2 {
        for cx in 0..cw {
            let ci = cy * cw + cx;
            let cb = (f.u[ci] as f32 - 128.0) * c_scale;
            let cr = (f.v[ci] as f32 - 128.0) * c_scale;
            let mut sum = [0.0f32; 3];
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let i = (2 * cy + dy) * w + 2 * cx + dx;
                let yy = (f.y[i] as f32 - y_off) * y_scale;
                let r = yy + 2.0 * (1.0 - kr) * cr;
                let b = yy + 2.0 * (1.0 - kb) * cb;
                let g = (yy - kr * r - kb * b) / kg;
                f.y[i] = q(255.0 * (dkr * r + dkg * g + dkb * b));
                sum[0] += r;
                sum[1] += g;
                sum[2] += b;
            }
            let [r, g, b] = sum.map(|s| s * 0.25);
            let yy = dkr * r + dkg * g + dkb * b;
            f.u[ci] = q(128.0 + 255.0 * (b - yy) / (2.0 * (1.0 - dkb)));
            f.v[ci] = q(128.0 + 255.0 * (r - yy) / (2.0 * (1.0 - dkr)));
        }
    }
}

// ── raw frames: yuv_NNNN.bin ────────────────────────────────────────────────

pub const YUV_MAGIC: [u8; 8] = *b"ESYUV01\n";
pub const YUV_SCHEMA: &str = "easyscanner.yuv.v1";
/// `layout` 1: I420.
pub const LAYOUT_I420: u32 = 1;
const HEAD_BYTES: usize = 24;
/// No header is larger: a few keys of JSON.
const MAX_HEADER: usize = 64 * 1024;
/// No frame is wider or taller.
pub const MAX_SIDE: usize = 16_384;

fn pad8(n: usize) -> usize {
    n.div_ceil(8) * 8
}

/// Where a frame's planes are.
#[derive(Clone, Debug, PartialEq)]
struct Loc {
    file: usize,
    offset: u64,
    w: usize,
    h: usize,
}

/// The frames of a capture's `yuv_NNNN.bin` files, by timestamp.
#[derive(Debug, Default)]
pub struct Clips {
    files: Vec<PathBuf>,
    /// Each file's header.
    pub headers: Vec<Value>,
    frames: BTreeMap<i64, Loc>,
    /// What was read past: a frame cut short, a layout not known.
    pub notes: Vec<String>,
}

impl Clips {
    /// Index the files (their heads only; the planes are read on demand).
    pub fn index(files: &[PathBuf]) -> Result<Clips, String> {
        let mut c = Clips { files: files.to_vec(), ..Clips::default() };
        for (fi, path) in files.iter().enumerate() {
            let err = |e: io::Error| format!("{}: {e}", path.display());
            let mut f = File::open(path).map_err(err)?;
            let len = f.metadata().map_err(err)?.len();
            let mut head = [0u8; 12];
            f.read_exact(&mut head).map_err(err)?;
            if head[..8] != YUV_MAGIC {
                return Err(format!("{}: not a raw frame file", path.display()));
            }
            let n = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
            if n > MAX_HEADER || 12 + n as u64 > len {
                c.notes.push(format!("{}: a header of {n} bytes: not a raw frame file, skipped", path.display()));
                continue;
            }
            let mut text = vec![0u8; n];
            f.read_exact(&mut text).map_err(err)?;
            let header: Value = serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            if header["schema"] != YUV_SCHEMA {
                c.notes.push(format!("{}: schema {}, this reader knows {YUV_SCHEMA}: skipped", path.display(), header["schema"]));
                continue;
            }
            c.headers.push(header);
            let mut at = 12 + n as u64;
            loop {
                let mut fh = [0u8; HEAD_BYTES];
                if at == len {
                    break;
                }
                if f.seek(SeekFrom::Start(at)).is_err() || f.read_exact(&mut fh).is_err() {
                    c.notes.push(format!("{}: a frame's head cut short at byte {at}", path.display()));
                    break;
                }
                let ts = i64::from_le_bytes(fh[0..8].try_into().unwrap());
                let w = u32::from_le_bytes(fh[8..12].try_into().unwrap()) as usize;
                let h = u32::from_le_bytes(fh[12..16].try_into().unwrap()) as usize;
                let layout = u32::from_le_bytes(fh[16..20].try_into().unwrap());
                let bytes = u32::from_le_bytes(fh[20..24].try_into().unwrap()) as usize;
                let planes = at + HEAD_BYTES as u64;
                if planes + bytes as u64 > len {
                    c.notes.push(format!("{}: the frame at {ts} cut short", path.display()));
                    break;
                }
                let sized = (2..=MAX_SIDE).contains(&w) && (2..=MAX_SIDE).contains(&h) && w % 2 == 0 && h % 2 == 0;
                if layout == LAYOUT_I420 && sized && bytes == I420::bytes(w, h) {
                    c.frames.insert(ts, Loc { file: fi, offset: planes, w, h });
                } else {
                    c.notes.push(format!("{}: frame {ts}: layout {layout}, {w}x{h}, {bytes} bytes: skipped", path.display()));
                }
                at = planes + pad8(bytes) as u64;
            }
        }
        Ok(c)
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn contains(&self, ts_ns: i64) -> bool {
        self.frames.contains_key(&ts_ns)
    }

    pub fn timestamps(&self) -> impl Iterator<Item = i64> + '_ {
        self.frames.keys().copied()
    }

    /// The size of the frame at `ts_ns`.
    pub fn size(&self, ts_ns: i64) -> Option<(usize, usize)> {
        self.frames.get(&ts_ns).map(|l| (l.w, l.h))
    }

    /// The frame at `ts_ns`, read from its file; `None` when no file holds it.
    pub fn read(&self, ts_ns: i64) -> Option<Result<I420, String>> {
        let l = self.frames.get(&ts_ns)?;
        let path = &self.files[l.file];
        let read = || -> io::Result<Vec<u8>> {
            let mut f = File::open(path)?;
            f.seek(SeekFrom::Start(l.offset))?;
            let mut b = vec![0u8; I420::bytes(l.w, l.h)];
            f.read_exact(&mut b)?;
            Ok(b)
        };
        Some(read().map_err(|e| format!("{}: {e}", path.display())).map(|b| I420::from_planes(l.w, l.h, &b).expect("sized above")))
    }
}

/// Writes one `yuv_NNNN.bin`: as `.<name>.part`, renamed when finished.
pub struct ClipWriter {
    w: BufWriter<File>,
    part: PathBuf,
    path: PathBuf,
    frames: u64,
}

impl ClipWriter {
    /// A new file at `path` (which must not exist) with `header`'s keys
    /// after `schema`.
    pub fn create(path: &Path, header: &Value) -> io::Result<ClipWriter> {
        if path.exists() {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} exists", path.display())));
        }
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let part = path.with_file_name(format!(".{name}.part"));
        let file = OpenOptions::new().write(true).create_new(true).open(&part)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        let mut h = serde_json::json!({ "schema": YUV_SCHEMA });
        if let (Some(h), Value::Object(m)) = (h.as_object_mut(), header) {
            h.extend(m.clone());
        }
        let mut text = serde_json::to_vec(&h)?;
        while !(12 + text.len()).is_multiple_of(8) {
            text.push(b' ');
        }
        w.write_all(&YUV_MAGIC)?;
        w.write_all(&(text.len() as u32).to_le_bytes())?;
        w.write_all(&text)?;
        Ok(ClipWriter { w, part, path: path.to_path_buf(), frames: 0 })
    }

    pub fn write(&mut self, ts_ns: i64, f: &I420) -> io::Result<()> {
        let bytes = I420::bytes(f.w, f.h);
        self.w.write_all(&ts_ns.to_le_bytes())?;
        for v in [f.w as u32, f.h as u32, LAYOUT_I420, bytes as u32] {
            self.w.write_all(&v.to_le_bytes())?;
        }
        self.w.write_all(&f.y)?;
        self.w.write_all(&f.u)?;
        self.w.write_all(&f.v)?;
        self.w.write_all(&[0u8; 8][..pad8(bytes) - bytes])?;
        self.frames += 1;
        Ok(())
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Flush, and give the file its final name.
    pub fn finish(mut self) -> io::Result<u64> {
        self.w.flush()?;
        self.w.get_ref().sync_all()?;
        drop(self.w);
        fs::rename(&self.part, &self.path)?;
        Ok(self.frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Full-range BT.601 of an RGB colour, the JFIF way (`synth::Yuv`).
    fn jfif(rgb: [f64; 3]) -> [f64; 3] {
        let [r, g, b] = rgb;
        [
            0.299 * r + 0.587 * g + 0.114 * b,
            128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b,
            128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b,
        ]
    }

    /// Limited-range BT.709 of an RGB colour, from the standard's own
    /// constants (Rec. 709: Kr 0.2126, Kb 0.0722; Y 16–235, C 16–240).
    fn rec709_tv(rgb: [f64; 3]) -> [f64; 3] {
        let [r, g, b] = rgb.map(|c| c / 255.0);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        [16.0 + 219.0 * y, 128.0 + 224.0 * (b - y) / 1.8556, 128.0 + 224.0 * (r - y) / 1.5748]
    }

    fn flat(w: usize, h: usize, yuv: [f64; 3]) -> I420 {
        let q = |x: f64| x.round().clamp(0.0, 255.0) as u8;
        I420 { w, h, y: vec![q(yuv[0]); w * h], u: vec![q(yuv[1]); w * h / 4], v: vec![q(yuv[2]); w * h / 4] }
    }

    #[test]
    fn a_limited_bt709_frame_becomes_the_cameras_full_range_bt601() {
        // the laser's colour, a dark and a light grey, saturated primaries
        for rgb in [[255.0, 40.0, 70.0], [30.0, 30.0, 30.0], [200.0, 200.0, 200.0], [0.0, 0.0, 255.0], [0.0, 255.0, 0.0], [255.0, 0.0, 0.0]] {
            let mut f = flat(4, 4, rec709_tv(rgb));
            to_camera(&mut f, Colour { range: Range::Limited, matrix: Matrix::Bt709 });
            let want = jfif(rgb);
            let got = [f.y[0], f.u[0], f.v[0]].map(f64::from);
            for i in 0..3 {
                // the 8-bit film quantises: a step of it is 255/219 of the camera's
                assert!((got[i] - want[i]).abs() <= 2.0, "{rgb:?}: {got:?} vs {want:?}");
            }
            assert!(f.y.iter().all(|&y| y == f.y[0]));
        }
    }

    /// The conversion is the linear map limited BT.709 Y'CbCr → full BT.601
    /// Y'CbCr, in double precision here, clamped only at the end: also for
    /// values whose R'G'B' lies outside the cube.
    #[test]
    fn the_conversion_is_linear_and_clamps_only_when_it_quantises() {
        let to_rgb = |y: f64, cb: f64, cr: f64, kr: f64, kb: f64| {
            let r = y + 2.0 * (1.0 - kr) * cr;
            let b = y + 2.0 * (1.0 - kb) * cb;
            [r, (y - kr * r - kb * b) / (1.0 - kr - kb), b]
        };
        let (dkr, dkb) = (0.299, 0.114);
        // a stripe's edge after a lossy encode: strong chroma on dark and light luma
        for (y, u, v) in [(16u8, 60u8, 230u8), (40, 200, 220), (235, 30, 40), (120, 16, 240), (90, 128, 128), (180, 240, 16)] {
            let mut f = flat(2, 2, [y as f64, u as f64, v as f64]);
            to_camera(&mut f, Colour { range: Range::Limited, matrix: Matrix::Bt709 });
            let [r, g, b] = to_rgb((y as f64 - 16.0) / 219.0, (u as f64 - 128.0) / 224.0, (v as f64 - 128.0) / 224.0, 0.2126, 0.0722);
            let yy = dkr * r + (1.0 - dkr - dkb) * g + dkb * b;
            let want = [255.0 * yy, 128.0 + 255.0 * (b - yy) / (2.0 * (1.0 - dkb)), 128.0 + 255.0 * (r - yy) / (2.0 * (1.0 - dkr))]
                .map(|x: f64| x.round().clamp(0.0, 255.0));
            let got = [f.y[0], f.u[0], f.v[0]].map(f64::from);
            for i in 0..3 {
                assert!((got[i] - want[i]).abs() <= 1.0, "Y'CbCr {:?}: {got:?} vs {want:?}", (y, u, v));
            }
        }
    }

    #[test]
    fn the_cameras_colours_are_left_alone_and_chroma_is_the_blocks_mean() {
        let mut f = I420 { w: 2, h: 2, y: vec![0, 50, 100, 255], u: vec![90], v: vec![200] };
        let same = f.clone();
        to_camera(&mut f, Colour::CAMERA);
        assert_eq!(f, same);
        // full-range BT.709 grey ramp: Y is the same grey in any matrix, chroma stays neutral
        let mut g = I420 { w: 2, h: 2, y: vec![0, 50, 100, 255], u: vec![128], v: vec![128] };
        to_camera(&mut g, Colour { range: Range::Full, matrix: Matrix::Bt709 });
        assert_eq!((g.y.clone(), g.u[0], g.v[0]), (vec![0, 50, 100, 255], 128, 128));
    }

    #[test]
    fn a_raw_frame_file_out_of_bounds_is_skipped() {
        let d = std::env::temp_dir().join(format!("es-host-yuv-bounds-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        // a header that says it is 4 GiB long, another schema, and a frame of an absurd size
        let mut huge = YUV_MAGIC.to_vec();
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        fs::write(d.join("yuv_0001.bin"), &huge).unwrap();
        let mut other = ClipWriter::create(&d.join("yuv_0002.bin"), &serde_json::json!({"chunk": 2})).unwrap();
        other.write(1, &I420 { w: 16, h: 16, y: vec![0; 256], u: vec![0; 64], v: vec![0; 64] }).unwrap();
        other.finish().unwrap();
        let bytes = fs::read(d.join("yuv_0002.bin")).unwrap();
        let text = String::from_utf8_lossy(&bytes).replace("easyscanner.yuv.v1", "easyscanner.yuv.v9");
        fs::write(d.join("yuv_0002.bin"), text.as_bytes()).unwrap();
        let mut big = ClipWriter::create(&d.join("yuv_0003.bin"), &serde_json::json!({"chunk": 3})).unwrap();
        big.write(2, &I420 { w: 16, h: 16, y: vec![0; 256], u: vec![0; 64], v: vec![0; 64] }).unwrap();
        big.finish().unwrap();
        let mut b = fs::read(d.join("yuv_0003.bin")).unwrap();
        let n = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        b[12 + n + 8..12 + n + 12].copy_from_slice(&100_000u32.to_le_bytes());
        fs::write(d.join("yuv_0003.bin"), &b).unwrap();
        let files: Vec<PathBuf> = (1..=3).map(|i| d.join(format!("yuv_{i:04}.bin"))).collect();
        let c = Clips::index(&files).unwrap();
        assert!(c.is_empty(), "{:?}", c.notes);
        assert_eq!(c.notes.len(), 3, "{:?}", c.notes);
        assert!(c.notes[0].contains("a header of 4294967295 bytes") && c.notes[1].contains("easyscanner.yuv.v9") && c.notes[2].contains("100000x16"));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn raw_frames_round_trip_through_their_file() {
        let d = std::env::temp_dir().join(format!("es-host-yuv-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        let path = d.join("yuv_0001.bin");
        let a = I420 { w: 6, h: 4, y: (0..24).collect(), u: vec![1, 2, 3, 4, 5, 6], v: vec![7, 8, 9, 10, 11, 12] };
        let b = I420 { w: 2, h: 2, y: vec![9; 4], u: vec![1], v: vec![2] };
        let mut w = ClipWriter::create(&path, &serde_json::json!({"chunk": 1, "source": "analysis"})).unwrap();
        w.write(100, &a).unwrap();
        w.write(200, &b).unwrap();
        assert!(!path.exists() && d.join(".yuv_0001.bin.part").exists(), "written under its .part name");
        assert_eq!(w.finish().unwrap(), 2);
        let bytes = fs::read(&path).unwrap();
        let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        assert_eq!((12 + n) % 8, 0);
        // 24-byte head + 36 bytes of planes padded to 40, then 24 + 6 padded to 8
        assert_eq!(bytes.len(), 12 + n + 24 + 40 + 24 + 8);
        let c = Clips::index(std::slice::from_ref(&path)).unwrap();
        assert_eq!(c.headers[0]["schema"], YUV_SCHEMA);
        assert_eq!(c.headers[0]["chunk"], 1);
        assert_eq!(c.timestamps().collect::<Vec<_>>(), [100, 200]);
        assert_eq!(c.read(100).unwrap().unwrap(), a);
        assert_eq!(c.read(200).unwrap().unwrap(), b);
        assert!(c.read(150).is_none());
        // a writer that died mid-frame: the frames before it are still good
        fs::write(&path, &bytes[..bytes.len() - 5]).unwrap();
        let c = Clips::index(&[path]).unwrap();
        assert_eq!((c.len(), c.notes.len()), (1, 1));
        fs::remove_dir_all(&d).unwrap();
    }
}
