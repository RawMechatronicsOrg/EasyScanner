//! Ring markers (docs/MARKERS.md in the Normal Scanner, where this file is from): a black dot with a coded ring around it,
//! found in the luma plane.
//!
//! The marker, in mm from its centre: the dot (0 – 3), white (3 – 6), the code
//! ring of `N` equal segments, black for 1 (6 – 9), the white quiet zone
//! (9 – 11). Bit `i` is the segment from `i·360/N` to `(i + 1)·360/N` degrees,
//! from the marker's +x towards its +y (y down as printed).
//!
//! The detector, in four stages:
//!
//! 1. **Dark blobs.** A pixel is dark when it is `margin` below the mean of
//!    any of three windows around it (25, 76 and 229 px at 1920 px, scaled to
//!    the frame: the small one for small dots, the large one so that the
//!    middle of a large dot is still dark); dark runs per row, joined into
//!    4-connected components. A component is kept by size (its moment
//!    ellipse's major axis between `min_diameter` and `max_diameter`), fill
//!    (an ellipse fills π/4 of the box of its own axes) and elongation (axis
//!    ratio ≥ `min_axis_ratio`), and when the white gap around it is there.
//! 2. **The ellipse.** Along the normals of the blob's moment ellipse (about
//!    one per pixel of the outline), the luma profile's edge is where it
//!    crosses the level halfway between the dot's black and the gap's white,
//!    nearest its steepest rise (sub-pixel, unmoved by a gradient of
//!    illumination). The two levels are the profile's own where they are
//!    clear, else a plane through the marker's (a narrow gap never reaches
//!    the paper's white under blur); on a blurred edge the level is then
//!    refined to halfway between the profile just before and just after the
//!    edge, which keeps the ring beyond a narrow gap from pulling the edge in.
//!    A least-squares conic with Sampson weights is fitted, points further
//!    than 3 robust sigmas are dropped (a laser stripe or a highlight across
//!    the dot), it is fitted again; then the edge is searched once more along
//!    the fitted ellipse's own normals and fitted again. The centre is the
//!    marker's place.
//! 3. **The ring.** The ellipse's axes are the local affine map from the
//!    marker's plane to the image (up to the in-plane rotation, which the
//!    code gives). Through it: the dot's black and the gap's white (the
//!    marker's own two levels), the gap (4.5 mm) and the quiet zone (10 mm),
//!    both of which must be white nearly all round (a dot inside something
//!    dark is not a marker), and the ring at 7.0, 7.5 and 8.0 mm,
//!    `SAMPLES_PER_BIT` samples per bit.
//! 4. **The code.** The bits at the phase at which the samples are most
//!    clearly two-valued, split at the middle of the ring's own two levels
//!    (blur leaves a short black segment greyer than the dot). A bit whose
//!    samples are not clearly one level is doubtful (unread). Then the table:
//!    an exact match of one rotation of one word, or, with one doubtful bit,
//!    an exact match of all the other bits to exactly one; anything else is
//!    no marker. Wrong bits are not corrected. The table's words and the
//!    rotations of each word are at least 4 bits apart, so another id or
//!    rotation needs 4 wrong bits, or 3 and a doubtful one; its mirror
//!    images are at least 2 bits from every word, so a mirrored marker read
//!    exactly, with one wrong bit or with one doubtful bit is no marker. The
//!    rotation is refined from the ring's black/white edges to a fraction of
//!    a sample.
//!
//! The code table is `markers/codes.json`, compiled in (`include_str!`) and
//! parsed once: the sheet, the host and this detector read the one file.

use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::OnceLock;

/// The marker's radii, mm: the dot, the white gap's outer edge, the ring's
/// outer edge, the quiet zone's outer edge.
pub const DOT_R: f64 = 3.0;
pub const GAP_R: f64 = 6.0;
pub const RING_R: f64 = 9.0;
pub const QUIET_R: f64 = 11.0;

/// Ring samples per bit, along the circle.
pub const SAMPLES_PER_BIT: usize = 8;

const CODES_JSON: &str = include_str!("../../../../markers/codes.json");
const NONE: u32 = u32::MAX;
/// The largest threshold window's half size: (2·2047 + 1)² · 255 < 2³².
const MAX_WINDOW_RADIUS: usize = 2047;

/// Rotate a ring word: bit `k` of the result is bit `(k + r) % bits` of `word`.
pub fn rotate(word: u32, r: u32, bits: u32) -> u32 {
    let m = (1u32 << bits) - 1;
    let r = r % bits;
    if r == 0 { word & m } else { ((word >> r) | (word << (bits - r))) & m }
}

/// A word read off a ring, matched to the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decoded {
    pub id: u32,
    /// The observed word is the table word rotated by this (`rotate(word, rotation)`).
    pub rotation: u32,
    /// 1 when the one doubtful bit was read the wrong way (the table says which), else 0.
    pub corrected: u32,
}

/// The code table (`markers/codes.json`): `bits` and the words, the
/// identifier being the position in the list.
#[derive(Clone, Debug)]
pub struct CodeTable {
    bits: u32,
    min_distance: u32,
    words: Vec<u32>,
    /// Every rotation of every word: `id << 8 | rotation`; NONE elsewhere.
    exact: Vec<u32>,
}

impl CodeTable {
    /// The table as `markers/make_codes.py` writes it: `bits`,
    /// `rule.min_distance` and `words` are read.
    pub fn from_json(text: &str) -> Result<CodeTable, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("codes.json: {e}"))?;
        let bits = v["bits"].as_u64().ok_or("codes.json: no bits")? as u32;
        let min_distance = v["rule"]["min_distance"].as_u64().ok_or("codes.json: no rule.min_distance")? as u32;
        let words = v["words"]
            .as_array()
            .ok_or("codes.json: no words")?
            .iter()
            .map(|w| w.as_u64().map(|w| w as u32).ok_or_else(|| format!("codes.json: bad word {w}")))
            .collect::<Result<Vec<u32>, String>>()?;
        CodeTable::new(bits, min_distance, words)
    }

    pub fn new(bits: u32, min_distance: u32, words: Vec<u32>) -> Result<CodeTable, String> {
        if !(4..=20).contains(&bits) {
            return Err(format!("codes: {bits} bits; 4 to 20 are supported"));
        }
        if words.len() >= (1 << 24) {
            return Err("codes: too many words".into());
        }
        let mut exact = vec![NONE; 1 << bits];
        for (id, &w) in words.iter().enumerate() {
            if w >> bits != 0 {
                return Err(format!("codes: word {id} ({w}) has more than {bits} bits"));
            }
            for r in 0..bits {
                let q = rotate(w, r, bits) as usize;
                if exact[q] != NONE {
                    return Err(format!("codes: word {id} is periodic or a rotation of another word"));
                }
                exact[q] = (id as u32) << 8 | r;
            }
        }
        Ok(CodeTable { bits, min_distance, words, exact })
    }

    /// `markers/codes.json` as compiled in.
    pub fn builtin() -> &'static CodeTable {
        static TABLE: OnceLock<CodeTable> = OnceLock::new();
        TABLE.get_or_init(|| CodeTable::from_json(CODES_JSON).expect("markers/codes.json"))
    }

    pub fn bits(&self) -> u32 {
        self.bits
    }

    pub fn min_distance(&self) -> u32 {
        self.min_distance
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Match an observed word (bit `k` = the `k`-th segment read): an exact
    /// match of one rotation of one word, else `None` (not a marker).
    pub fn decode(&self, word: u32) -> Option<Decoded> {
        self.decode_erased(word, 0)
    }

    /// As `decode`, with the bits of `erased` unread (doubtful): with no
    /// doubtful bit the word must match exactly; with one, every other bit
    /// must match exactly, and only one word may; with more, nothing. There
    /// is no correction of a wrong bit: at a distance of 4 between the words
    /// and between the rotations of each, a read then gives another id or
    /// rotation only with 4 wrong bits, or 3 and a doubtful one (a correction
    /// would make that 3, which a laser stripe across a small marker
    /// reaches). `corrected` is 1 when the doubtful bit was read wrong.
    pub fn decode_erased(&self, word: u32, erased: u32) -> Option<Decoded> {
        let mask = (1u32 << self.bits) - 1;
        let (word, erased) = (word & mask, erased & mask);
        let at = |x: u32| {
            let e = self.exact[x as usize];
            (e != NONE).then_some(Decoded { id: e >> 8, rotation: e & 0xff, corrected: (x != word) as u32 })
        };
        match erased.count_ones() {
            0 => at(word),
            1 => match (at(word & !erased), at(word | erased)) {
                (Some(d), None) | (None, Some(d)) => Some(d),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Detection tuning. Pixel sizes marked "at 1920 px" are scaled to the
/// frame's longer side, as `laser.rs` does.
#[derive(Clone, Copy, Debug)]
pub struct RingParams {
    /// Luma below the local mean for a pixel to be dark.
    pub margin: f32,
    /// The smallest threshold window, px at 1920 px (the others are 3x and 9x).
    pub window: f32,
    /// The dot's smallest major axis, px (not scaled: the ring needs the pixels).
    pub min_diameter: f32,
    /// The dot's largest major axis, px at 1920 px.
    pub max_diameter: f32,
    /// Minor over major axis: a circle tilted 70° is 0.34.
    pub min_axis_ratio: f32,
    /// Luma between the dot's black and the gap's white.
    pub min_contrast: f32,
}

impl Default for RingParams {
    fn default() -> Self {
        Self { margin: 10.0, window: 25.0, min_diameter: 6.0, max_diameter: 120.0, min_axis_ratio: 0.3, min_contrast: 25.0 }
    }
}

/// One marker found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingMarker {
    pub id: u32,
    /// The dot's centre, px (pixel centres on the integers).
    pub x: f64,
    pub y: f64,
    /// The dot's ellipse: semi-axes (a ≥ b), px, and the major axis's angle,
    /// degrees from the image's +x towards +y, in (-90, 90].
    pub a: f64,
    pub b: f64,
    pub angle: f64,
    /// Where the marker's +x points in the image, degrees from the image's +x
    /// towards +y, in [0, 360).
    pub rotation: f64,
    /// 1 when the ring's one doubtful bit was read the wrong way and the
    /// table put it right, else 0 (wrong bits are never corrected).
    pub corrected: u32,
    /// The gap's white minus the dot's black, luma.
    pub contrast: f64,
}

/// What the last detection did, for diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct RingStats {
    pub runs: u32,
    pub blobs: u32,
    pub candidates: u32,
    pub markers: u32,
}

#[derive(Clone, Copy, Debug)]
struct Run {
    y: u32,
    x0: u32,
    x1: u32,
}

#[derive(Clone, Copy, Debug)]
struct Acc {
    n: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    syy: f64,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
}

impl Acc {
    fn new(r: &Run) -> Acc {
        Acc { n: 0.0, sx: 0.0, sy: 0.0, sxx: 0.0, sxy: 0.0, syy: 0.0, x0: r.x0, x1: r.x1, y0: r.y, y1: r.y + 1 }
    }

    fn add(&mut self, r: &Run) {
        let (a, b, y) = (r.x0 as f64, r.x1 as f64 - 1.0, r.y as f64);
        let n = b - a + 1.0;
        let sx = n * (a + b) / 2.0;
        // Σ x² over a..=b
        let sq = |k: f64| k * (k + 1.0) * (2.0 * k + 1.0) / 6.0;
        let sxx = sq(b) - sq(a - 1.0);
        self.n += n;
        self.sx += sx;
        self.sy += n * y;
        self.sxx += sxx;
        self.sxy += sx * y;
        self.syy += n * y * y;
        self.x0 = self.x0.min(r.x0);
        self.x1 = self.x1.max(r.x1);
        self.y0 = self.y0.min(r.y);
        self.y1 = self.y1.max(r.y + 1);
    }
}

/// An ellipse: centre, semi-axes `a ≥ b`, the major axis's angle (radians).
#[derive(Clone, Copy, Debug)]
struct Ellipse {
    cx: f64,
    cy: f64,
    a: f64,
    b: f64,
    phi: f64,
}

impl Ellipse {
    /// The point at parameter `t`, the ellipse scaled by `k`.
    #[inline]
    fn at(&self, k: f64, t: f64) -> [f64; 2] {
        let (s, c) = self.phi.sin_cos();
        let (u, v) = (k * self.a * t.cos(), k * self.b * t.sin());
        [self.cx + c * u - s * v, self.cy + s * u + c * v]
    }

    /// The outward unit normal at parameter `t`.
    #[inline]
    fn normal(&self, t: f64) -> [f64; 2] {
        let (s, c) = self.phi.sin_cos();
        let (u, v) = (t.cos() / self.a, t.sin() / self.b);
        let n = [c * u - s * v, s * u + c * v];
        let l = n[0].hypot(n[1]);
        [n[0] / l, n[1] / l]
    }
}

/// The luma plane, borrowed.
#[derive(Clone, Copy)]
struct Img<'a> {
    data: &'a [u8],
    w: usize,
    h: usize,
    stride: usize,
}

impl Img<'_> {
    /// Bilinear luma at `(x, y)` (pixel centres on the integers); None outside.
    #[inline]
    fn at(&self, x: f64, y: f64) -> Option<f64> {
        if !(x >= 0.0 && y >= 0.0 && x <= (self.w - 1) as f64 && y <= (self.h - 1) as f64) {
            return None;
        }
        let (x0, y0) = ((x as usize).min(self.w - 2), (y as usize).min(self.h - 2));
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let i = y0 * self.stride + x0;
        let d = self.data;
        let top = d[i] as f64 * (1.0 - fx) + d[i + 1] as f64 * fx;
        let bot = d[i + self.stride] as f64 * (1.0 - fx) + d[i + self.stride + 1] as f64 * fx;
        Some(top * (1.0 - fy) + bot * fy)
    }
}

/// Reusable detector: owns the integral image, the runs and the components'
/// buffers, so a frame allocates little once warmed up.
pub struct RingDetector {
    table: CodeTable,
    integral: Vec<u32>,
    bands: Vec<Vec<Run>>,
    runs: Vec<Run>,
    row_start: Vec<u32>,
    parent: Vec<u32>,
    blob_of: Vec<u32>,
    accs: Vec<Acc>,
    cands: Vec<Ellipse>,
    pub stats: RingStats,
}

impl RingDetector {
    pub fn new(table: &CodeTable) -> RingDetector {
        RingDetector {
            table: table.clone(),
            integral: Vec::new(),
            bands: Vec::new(),
            runs: Vec::new(),
            row_start: Vec::new(),
            parent: Vec::new(),
            blob_of: Vec::new(),
            accs: Vec::new(),
            cands: Vec::new(),
            stats: RingStats::default(),
        }
    }

    pub fn table(&self) -> &CodeTable {
        &self.table
    }

    /// Find the markers in a luma plane (`height` rows of `width` pixels,
    /// `stride` bytes apart). Fills `out`, ordered by id, then y.
    pub fn detect(&mut self, luma: &[u8], width: usize, height: usize, stride: usize, p: &RingParams, out: &mut Vec<RingMarker>) {
        out.clear();
        self.stats = RingStats::default();
        let (w, h) = (width, height);
        if w < 16 || h < 16 || stride < w || luma.len() < (h - 1) * stride + w {
            return;
        }
        let s = (w.max(h) as f64 / 1920.0).max(0.25);
        let r1 = ((p.window as f64 * s - 1.0) / 2.0).round().max(2.0) as usize;
        // the summed-area table is u32 and wraps: a box's sum is exact while it stays below 2^32, i.e.
        // (2r + 1)² · 255 < 2^32, r ≤ 2047; capping the window (only a huge `window` on a huge frame
        // reaches it) is cheaper than a u64 table twice the size
        let radii = [r1, 3 * r1 + 1, 9 * r1 + 4].map(|r| r.min(MAX_WINDOW_RADIUS));
        self.integrate(luma, w, h, stride);
        self.threshold(luma, w, h, stride, radii, p.margin.max(0.0) as u64);
        self.label(h);
        self.candidates(p, s);
        let img = Img { data: luma, w, h, stride };
        let table = &self.table;
        let found: Vec<RingMarker> = self.cands.par_iter().filter_map(|c| read_marker(&img, c, table, p)).collect();
        out.extend(found);
        out.sort_by(|a, b| a.id.cmp(&b.id).then(a.y.total_cmp(&b.y)).then(a.x.total_cmp(&b.x)));
        self.stats.markers = out.len() as u32;
    }

    /// Summed-area table, (w + 1) x (h + 1), wrapping u32: a box's sum is
    /// exact as long as it is below 2³².
    fn integrate(&mut self, luma: &[u8], w: usize, h: usize, stride: usize) {
        let iw = w + 1;
        self.integral.clear();
        self.integral.resize(iw * (h + 1), 0);
        self.integral[iw..].par_chunks_mut(iw).enumerate().for_each(|(y, row)| {
            let src = &luma[y * stride..y * stride + w];
            let mut acc = 0u32;
            row[0] = 0;
            for (o, &v) in row[1..].iter_mut().zip(src) {
                acc = acc.wrapping_add(v as u32);
                *o = acc;
            }
        });
        for y in 1..h {
            let (prev, cur) = self.integral.split_at_mut((y + 1) * iw);
            let prev = &prev[y * iw..];
            for (c, &p) in cur[..iw].iter_mut().zip(prev) {
                *c = c.wrapping_add(p);
            }
        }
    }

    /// Dark runs per row: a pixel is dark when it is `margin` below the mean
    /// of any of the windows of half-size `radii`.
    fn threshold(&mut self, luma: &[u8], w: usize, h: usize, stride: usize, radii: [usize; 3], margin: u64) {
        let n_bands = (rayon::current_num_threads() * 4).min(h.div_ceil(8)).max(1);
        let band_rows = h.div_ceil(n_bands);
        if self.bands.len() < n_bands {
            self.bands.resize_with(n_bands, Vec::new);
        }
        let iw = w + 1;
        let integral = &self.integral;
        self.bands[..n_bands].par_iter_mut().enumerate().for_each(|(bi, runs)| {
            runs.clear();
            let y0 = bi * band_rows;
            let y1 = ((bi + 1) * band_rows).min(h);
            for y in y0..y1 {
                let row = &luma[y * stride..y * stride + w];
                let ys = radii.map(|r| (y.saturating_sub(r), (y + r + 1).min(h)));
                let mut start: Option<u32> = None;
                for (x, &px) in row.iter().enumerate() {
                    let v = px as u64 + margin;
                    let mut dark = false;
                    for (k, &r) in radii.iter().enumerate() {
                        let (ya, yb) = ys[k];
                        let (xa, xb) = (x.saturating_sub(r), (x + r + 1).min(w));
                        let sum = integral[yb * iw + xb]
                            .wrapping_sub(integral[ya * iw + xb])
                            .wrapping_sub(integral[yb * iw + xa])
                            .wrapping_add(integral[ya * iw + xa]) as u64;
                        if v * (((yb - ya) * (xb - xa)) as u64) < sum {
                            dark = true;
                            break;
                        }
                    }
                    match (dark, start) {
                        (true, None) => start = Some(x as u32),
                        (false, Some(x0)) => {
                            runs.push(Run { y: y as u32, x0, x1: x as u32 });
                            start = None;
                        }
                        _ => {}
                    }
                }
                if let Some(x0) = start {
                    runs.push(Run { y: y as u32, x0, x1: w as u32 });
                }
            }
        });
        self.runs.clear();
        for band in &self.bands[..n_bands] {
            self.runs.extend_from_slice(band);
        }
        self.row_start.clear();
        self.row_start.resize(h + 1, 0);
        for r in &self.runs {
            self.row_start[r.y as usize + 1] += 1;
        }
        for y in 0..h {
            self.row_start[y + 1] += self.row_start[y];
        }
        self.stats.runs = self.runs.len() as u32;
    }

    /// 4-connected components of the runs (union-find), and their moments.
    fn label(&mut self, h: usize) {
        let n = self.runs.len();
        self.parent.clear();
        self.parent.extend(0..n as u32);
        fn find(parent: &mut [u32], mut i: u32) -> u32 {
            while parent[i as usize] != i {
                let g = parent[parent[i as usize] as usize];
                parent[i as usize] = g;
                i = g;
            }
            i
        }
        for y in 1..h {
            let (mut i, a1) = (self.row_start[y - 1] as usize, self.row_start[y] as usize);
            let (mut j, b1) = (a1, self.row_start[y + 1] as usize);
            while i < a1 && j < b1 {
                let (ri, rj) = (self.runs[i], self.runs[j]);
                if ri.x0 < rj.x1 && rj.x0 < ri.x1 {
                    let (a, b) = (find(&mut self.parent, i as u32), find(&mut self.parent, j as u32));
                    if a != b {
                        let (lo, hi) = (a.min(b), a.max(b));
                        self.parent[hi as usize] = lo;
                    }
                }
                if ri.x1 < rj.x1 { i += 1 } else { j += 1 }
            }
        }
        self.blob_of.clear();
        self.blob_of.resize(n, NONE);
        self.accs.clear();
        for i in 0..n {
            let root = find(&mut self.parent, i as u32) as usize;
            let r = self.runs[i];
            if self.blob_of[root] == NONE {
                self.blob_of[root] = self.accs.len() as u32;
                self.accs.push(Acc::new(&r));
            }
            self.accs[self.blob_of[root] as usize].add(&r);
        }
        self.stats.blobs = self.accs.len() as u32;
    }

    /// The blobs that may be a marker's dot, as their moment ellipses.
    fn candidates(&mut self, p: &RingParams, s: f64) {
        self.cands.clear();
        let min_d = (p.min_diameter as f64).max(3.0);
        let max_d = (p.max_diameter as f64 * s).max(2.0 * min_d);
        let min_ratio = p.min_axis_ratio as f64;
        let min_area = PI / 4.0 * min_d * min_d * min_ratio * 0.5;
        for acc in &self.accs {
            if acc.n < min_area || (acc.x1 - acc.x0) as f64 > max_d * 1.2 || (acc.y1 - acc.y0) as f64 > max_d * 1.2 {
                continue;
            }
            let (mx, my) = (acc.sx / acc.n, acc.sy / acc.n);
            // a pixel is a unit square: its own variance 1/12 on each axis
            let vxx = acc.sxx / acc.n - mx * mx + 1.0 / 12.0;
            let vyy = acc.syy / acc.n - my * my + 1.0 / 12.0;
            let vxy = acc.sxy / acc.n - mx * my;
            let (l1, l2, phi) = eig2(vxx, vxy, vyy);
            if l2 <= 0.0 {
                continue;
            }
            let (a, b) = (2.0 * l1.sqrt(), 2.0 * l2.sqrt());
            if 2.0 * a < min_d || 2.0 * a > max_d || b / a < min_ratio {
                continue;
            }
            let fill = acc.n / (4.0 * a * b);
            if !(0.70..=0.87).contains(&fill) {
                continue;
            }
            self.cands.push(Ellipse { cx: mx, cy: my, a, b, phi });
        }
        self.stats.candidates = self.cands.len() as u32;
    }
}

/// Eigen-decomposition of the symmetric [[a, b], [b, c]]: (λ1 ≥ λ2, the angle of λ1's vector).
fn eig2(a: f64, b: f64, c: f64) -> (f64, f64, f64) {
    let m = (a + c) / 2.0;
    let d = (((a - c) / 2.0).powi(2) + b * b).sqrt();
    (m + d, m - d, 0.5 * (2.0 * b).atan2(a - c))
}

fn median(v: &mut [f64]) -> f64 {
    let k = v.len() / 2;
    let (_, m, _) = v.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    *m
}

/// Stages 2 to 4 for one candidate blob.
fn read_marker(img: &Img, blob: &Ellipse, table: &CodeTable, p: &RingParams) -> Option<RingMarker> {
    let min_contrast = p.min_contrast as f64;
    if !quick_gap(img, blob, min_contrast) {
        return None;
    }
    let mut pts = Vec::with_capacity(240);
    let first = fit_dot(img, blob, min_contrast, &mut pts)?;
    let e = fit_dot(img, &first, min_contrast, &mut pts)?;
    if e.b / e.a < p.min_axis_ratio as f64 * 0.9 || (e.a / first.a - 1.0).abs() > 0.2 {
        return None;
    }
    read_ring(img, &e, table, min_contrast)
}

/// Cheap first look: the white gap must be there around the blob, on the
/// moment ellipse scaled by 1.5 (the gap's middle).
fn quick_gap(img: &Img, e: &Ellipse, min_contrast: f64) -> bool {
    let Some(inner) = img.at(e.cx, e.cy) else { return false };
    let mut white = 0;
    for k in 0..16 {
        let [x, y] = e.at(1.5, 2.0 * PI * k as f64 / 16.0);
        match img.at(x, y) {
            Some(v) if v > inner + 0.6 * min_contrast => white += 1,
            Some(_) => {}
            None => return false,
        }
    }
    white >= 13
}

/// A plane `v = p0 + p1·dx + p2·dy` through the upper (`upper`) or lower
/// envelope of the values: fitted, then refitted twice to the half of the
/// points on the envelope's side of it.
fn envelope_plane(xy: &[[f64; 2]], v: &[f64], upper: bool) -> [f64; 3] {
    let n = v.len();
    let mut keep = vec![true; n];
    let mut p = [0.0; 3];
    for _ in 0..3 {
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        for i in (0..n).filter(|&i| keep[i]) {
            let r = [1.0, xy[i][0], xy[i][1]];
            for a in 0..3 {
                atb[a] += r[a] * v[i];
                for b in 0..3 {
                    ata[a][b] += r[a] * r[b];
                }
            }
        }
        // a tiny ridge keeps the slopes at 0 when the points do not span the plane
        for (a, row) in ata.iter_mut().enumerate().skip(1) {
            row[a] += 1e-6;
        }
        let Some(q) = solve3(ata, atb) else { break };
        p = q;
        let r: Vec<f64> = (0..n).map(|i| v[i] - (p[0] + p[1] * xy[i][0] + p[2] * xy[i][1])).collect();
        let med = median(&mut r.clone());
        for i in 0..n {
            keep[i] = if upper { r[i] >= med } else { r[i] <= med };
        }
    }
    p
}

fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let piv = (col..3).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..3 {
            let f = a[r][col] / a[col][col];
            for c in col..3 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0; 3];
    for r in (0..3).rev() {
        let s: f64 = (r + 1..3).map(|c| a[r][c] * x[c]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// A plane `v = p0 + p1·dx + p2·dy` through samples `(v, [dx, dy])`, fitted
/// three times, each time to the samples within 2.5 robust sigmas (and 2
/// luma) of the last fit.
fn trimmed_plane(s: &[(f64, [f64; 2])]) -> Option<[f64; 3]> {
    let mut keep = vec![true; s.len()];
    let mut p = [0.0; 3];
    for _ in 0..3 {
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        for (i, (v, d)) in s.iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let r = [1.0, d[0], d[1]];
            for a in 0..3 {
                atb[a] += r[a] * v;
                for b in 0..3 {
                    ata[a][b] += r[a] * r[b];
                }
            }
        }
        p = solve3(ata, atb)?;
        let mut res: Vec<f64> = s.iter().map(|(v, d)| v - (p[0] + p[1] * d[0] + p[2] * d[1])).collect();
        let med = median(&mut res.clone());
        let mut dev: Vec<f64> = res.iter().map(|r| (r - med).abs()).collect();
        let thr = (2.5 * 1.4826 * median(&mut dev)).max(2.0);
        for (k, r) in keep.iter_mut().zip(res.iter_mut()) {
            *k = (*r - med).abs() <= thr;
        }
    }
    Some(p)
}

/// One luma profile along an edge normal.
struct Profile {
    q: [f64; 2],
    n: [f64; 2],
    s0: f64,
    step: f64,
    at: usize,
    len: usize,
    l_in: f64,
    l_out: f64,
}

/// Edge points around `e`: along each of `e`'s normals, where the luma
/// profile crosses the level halfway between the dot's black and the gap's
/// white, nearest the steepest rise; then a robust conic fit. None: not an
/// ellipse. The two levels are each profile's own (its inner end, its
/// brightest) where they are clear, else a plane through the marker's
/// (where the gap is narrow, blur keeps it from reaching the paper's white:
/// halfway to that dimmer white would move the edge in on that side only).
fn fit_dot(img: &Img, e: &Ellipse, min_contrast: f64, pts: &mut Vec<[f64; 2]>) -> Option<Ellipse> {
    pts.clear();
    // about one edge point per pixel of the outline
    let k_n = ((2.0 * PI * ((e.a * e.a + e.b * e.b) / 2.0).sqrt()).round() as usize).clamp(48, 240);
    let mut buf: Vec<f64> = Vec::with_capacity(k_n * 32);
    let mut profs: Vec<Profile> = Vec::with_capacity(k_n);
    for k in 0..k_n {
        let t = 2.0 * PI * k as f64 / k_n as f64;
        let q = e.at(1.0, t);
        let n = e.normal(t);
        // the distance from the centre to the tangent: the gap (to 2x) is about that wide along the normal
        let hsup = (q[0] - e.cx) * n[0] + (q[1] - e.cy) * n[1];
        if hsup <= 1.0 {
            continue;
        }
        let step = (hsup / 12.0).clamp(0.2, 0.5);
        let (s0, s1) = (-0.45 * hsup, 0.7 * hsup);
        let m = ((s1 - s0) / step) as usize + 1;
        if !(6..=400).contains(&m) {
            continue;
        }
        let at = buf.len();
        let mut inside = true;
        // each profile sample the mean of three along the edge, half a pixel apart
        let tg = [-0.5 * n[1], 0.5 * n[0]];
        for i in 0..m {
            let s = s0 + i as f64 * step;
            let (x, y) = (q[0] + s * n[0], q[1] + s * n[1]);
            match (img.at(x - tg[0], y - tg[1]), img.at(x, y), img.at(x + tg[0], y + tg[1])) {
                (Some(a), Some(b), Some(c)) => buf.push((a + b + c) / 3.0),
                _ => {
                    inside = false;
                    break;
                }
            }
        }
        if !inside {
            buf.truncate(at);
            continue;
        }
        let prof = &buf[at..];
        let n_in = (m / 5).max(2);
        let l_in = prof[..n_in].iter().sum::<f64>() / n_in as f64;
        let l_out = (1..m - 1).map(|i| (prof[i - 1] + prof[i] + prof[i + 1]) / 3.0).fold(f64::MIN, f64::max);
        profs.push(Profile { q, n, s0, step, at, len: m, l_in, l_out });
    }
    if profs.len() < 12 {
        return None;
    }
    let xy: Vec<[f64; 2]> = profs.iter().map(|p| [p.q[0] - e.cx, p.q[1] - e.cy]).collect();
    let white = envelope_plane(&xy, &profs.iter().map(|p| p.l_out).collect::<Vec<_>>(), true);
    let black = envelope_plane(&xy, &profs.iter().map(|p| p.l_in).collect::<Vec<_>>(), false);
    for (p, d) in profs.iter().zip(&xy) {
        let w = p.l_out.max(white[0] + white[1] * d[0] + white[2] * d[1]);
        let b = p.l_in.min(black[0] + black[1] * d[0] + black[2] * d[1]);
        if w - b < min_contrast || p.l_out - p.l_in < 0.5 * min_contrast {
            continue;
        }
        let level = 0.5 * (b + w);
        let prof = &buf[p.at..p.at + p.len];
        let m = p.len;
        let steep = (1..m - 1).max_by(|&i, &j| (prof[i + 1] - prof[i - 1]).total_cmp(&(prof[j + 1] - prof[j - 1]))).unwrap();
        // the crossing of the level nearest the steepest rise
        let mut found = None;
        'search: for d in 0..m {
            for j in [steep as isize - d as isize, steep as isize + d as isize] {
                if j >= 0 && (j as usize) + 1 < m {
                    let j = j as usize;
                    if prof[j] < level && prof[j + 1] >= level {
                        found = Some(j as f64 + (level - prof[j]) / (prof[j + 1] - prof[j]));
                        break 'search;
                    }
                }
            }
        }
        let Some(mut fi) = found else { continue };
        // then the level halfway between the profile `d` before and `d` after the edge: a blurred
        // step is symmetric about its middle, and whatever is further away (a ring segment beyond
        // a narrow gap, the dot's far side) weighs less the nearer the two points are
        let g_max = (prof[steep + 1] - prof[steep - 1]) / (2.0 * p.step);
        let sigma = ((w - b) / (g_max.max(1e-6) * (2.0 * PI).sqrt())).clamp(0.3, 4.0);
        let d = ((1.5 * sigma + 1.0) / p.step).min(0.25 * (m - 1) as f64);
        let f = |x: f64| {
            let x = x.clamp(0.0, (m - 1) as f64);
            let i = (x as usize).min(m - 2);
            prof[i] + (prof[i + 1] - prof[i]) * (x - i as f64)
        };
        // (a sharp edge has nothing near enough to move it: the plain level is the better there)
        for _ in 0..if sigma > 0.7 { 3 } else { 0 } {
            let level = 0.5 * (f(fi - d) + f(fi + d));
            let (lo, hi) = ((fi - d).max(0.0) as usize, ((fi + d).ceil() as usize).min(m - 1));
            let mut best: Option<f64> = None;
            for j in lo..hi {
                if prof[j] < level && prof[j + 1] >= level {
                    let x = j as f64 + (level - prof[j]) / (prof[j + 1] - prof[j]);
                    if best.is_none_or(|b| (x - fi).abs() < (b - fi).abs()) {
                        best = Some(x);
                    }
                }
            }
            match best {
                Some(x) => fi = x,
                None => break,
            }
        }
        let s = p.s0 + fi * p.step;
        pts.push([p.q[0] + s * p.n[0], p.q[1] + s * p.n[1]]);
    }
    if pts.len() < 12 || pts.len() * 10 < k_n * 7 {
        return None;
    }
    robust_ellipse(pts, [e.cx, e.cy], e.a)
}

/// Least-squares conic `A u² + B uv + C v² + D u + E v = 1` in coordinates
/// centred on `c0` and scaled by `1 / scale`, Sampson-weighted, points
/// further than 3 robust sigmas (and 0.3 px) dropped. None: no ellipse, or
/// too few points kept, or too far off.
fn robust_ellipse(pts: &[[f64; 2]], c0: [f64; 2], scale: f64) -> Option<Ellipse> {
    let n = pts.len();
    let uv: Vec<[f64; 2]> = pts.iter().map(|p| [(p[0] - c0[0]) / scale, (p[1] - c0[1]) / scale]).collect();
    let mut keep = vec![true; n];
    let mut wgt = vec![1.0; n];
    let mut conic = [0.0; 5];
    let mut dist = vec![0.0; n];
    for iter in 0..5 {
        conic = fit_conic(&uv, &keep, &wgt)?;
        let [a, b, c, d, e] = conic;
        for i in 0..n {
            let [u, v] = uv[i];
            let q = a * u * u + b * u * v + c * v * v + d * u + e * v - 1.0;
            let (gx, gy) = (2.0 * a * u + b * v + d, b * u + 2.0 * c * v + e);
            let g2 = (gx * gx + gy * gy).max(1e-12);
            dist[i] = q.abs() / g2.sqrt() * scale;
            wgt[i] = 1.0 / g2;
        }
        if iter >= 1 {
            let mut kd: Vec<f64> = (0..n).filter(|&i| keep[i]).map(|i| dist[i]).collect();
            let sigma = 1.4826 * median(&mut kd);
            let thr = (3.0 * sigma).max(0.3);
            for i in 0..n {
                keep[i] = dist[i] <= thr;
            }
        }
    }
    let kept = keep.iter().filter(|&&k| k).count();
    if kept < 12 || kept * 10 < n * 7 {
        return None;
    }
    let el = conic_ellipse(conic, c0, scale)?;
    let rms = ((0..n).filter(|&i| keep[i]).map(|i| dist[i] * dist[i]).sum::<f64>() / kept as f64).sqrt();
    if rms > (0.03 * el.b).max(0.25) {
        return None;
    }
    Some(el)
}

fn fit_conic(uv: &[[f64; 2]], keep: &[bool], w: &[f64]) -> Option<[f64; 5]> {
    let mut ata = [[0.0f64; 5]; 5];
    let mut atb = [0.0f64; 5];
    for i in 0..uv.len() {
        if !keep[i] {
            continue;
        }
        let [u, v] = uv[i];
        let row = [u * u, u * v, v * v, u, v];
        for r in 0..5 {
            atb[r] += w[i] * row[r];
            for c in r..5 {
                ata[r][c] += w[i] * row[r] * row[c];
            }
        }
    }
    for r in 0..5 {
        for c in 0..r {
            ata[r][c] = ata[c][r];
        }
    }
    solve5(ata, atb)
}

/// Gaussian elimination with partial pivoting.
fn solve5(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> Option<[f64; 5]> {
    for col in 0..5 {
        let piv = (col..5).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-14 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..5 {
            let f = a[r][col] / a[col][col];
            for c in col..5 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0; 5];
    for r in (0..5).rev() {
        let s: f64 = (r + 1..5).map(|c| a[r][c] * x[c]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

fn conic_ellipse(p: [f64; 5], c0: [f64; 2], scale: f64) -> Option<Ellipse> {
    let [a, b, c, d, e] = p;
    let det = a * c - b * b / 4.0;
    if det <= 0.0 {
        return None;
    }
    // centre: [[a, b/2], [b/2, c]] u = -[d, e] / 2
    let uc = (-d / 2.0 * c + e / 2.0 * b / 2.0) / det;
    let vc = (-e / 2.0 * a + d / 2.0 * b / 2.0) / det;
    let k = 1.0 + a * uc * uc + b * uc * vc + c * vc * vc;
    if k <= 0.0 {
        return None;
    }
    let (l1, l2, phi) = eig2(a / k, b / 2.0 / k, c / k);
    if l2 <= 0.0 {
        return None;
    }
    // the smaller eigenvalue is the major axis: its vector is perpendicular to l1's
    Some(Ellipse {
        cx: c0[0] + uc * scale,
        cy: c0[1] + vc * scale,
        a: scale / l2.sqrt(),
        b: scale / l1.sqrt(),
        phi: phi + PI / 2.0,
    })
}

/// Stages 3 and 4: the levels, the gap and the quiet zone, the ring's bits
/// and the table.
fn read_ring(img: &Img, e: &Ellipse, table: &CodeTable, min_contrast: f64) -> Option<RingMarker> {
    // a sample: its luma and its place relative to the centre
    let at = |r_mm: f64, t: f64| -> Option<(f64, [f64; 2])> {
        let [x, y] = e.at(r_mm / DOT_R, t);
        img.at(x, y).map(|v| (v, [x - e.cx, y - e.cy]))
    };
    // the paper's white as a plane over the marker (the light falls off across it), fitted to the
    // gap (4.5 mm) and the quiet zone (10 mm), trimmed of what is far off it either way (a laser
    // across the white, a dark intrusion)
    let mut gap = Vec::with_capacity(48);
    for k in 0..48 {
        gap.push(at(4.5, 2.0 * PI * (k as f64 + 0.5) / 48.0)?);
    }
    let mut quiet = Vec::with_capacity(64);
    for k in 0..64 {
        quiet.push(at(10.0, 2.0 * PI * (k as f64 + 0.5) / 64.0)?);
    }
    let whites: Vec<(f64, [f64; 2])> = gap.iter().chain(&quiet).copied().collect();
    let paper_plane = trimmed_plane(&whites)?;
    let paper_at = |d: [f64; 2]| paper_plane[0] + paper_plane[1] * d[0] + paper_plane[2] * d[1];
    // the dot's black, as a fraction of the paper's white where it is (ink reflects a share of the light)
    let mut buf: Vec<f64> = Vec::with_capacity(32);
    let (v0, _) = at(0.0, 0.0)?;
    buf.push(v0);
    for r in [0.75, 1.5] {
        for k in 0..12 {
            buf.push(at(r, 2.0 * PI * k as f64 / 12.0)?.0);
        }
    }
    let black = median(&mut buf);
    let white = paper_plane[0];
    let contrast = white - black;
    if contrast < min_contrast {
        return None;
    }
    let ink = black / white;
    // 0 the ink's black, 1 the paper's white, under the light where the sample is
    let norm = |(v, d): (f64, [f64; 2])| (v / paper_at(d).max(1.0) - ink) / (1.0 - ink);
    let gap: Vec<f64> = gap.into_iter().map(norm).collect();
    let quiet: Vec<f64> = quiet.into_iter().map(norm).collect();
    if gap.iter().filter(|&&v| v < 0.5).count() > 4 || quiet.iter().filter(|&&v| v < 0.5).count() > 8 {
        return None;
    }
    // the ring
    let nb = table.bits() as usize;
    let m = SAMPLES_PER_BIT;
    let ns = nb * m;
    let mut ring = Vec::with_capacity(ns);
    for j in 0..ns {
        let t = 2.0 * PI * (j as f64 + 0.5) / ns as f64;
        ring.push((norm(at(7.0, t)?) + norm(at(7.5, t)?) + norm(at(8.0, t)?)) / 3.0);
    }
    // the phase at which the bits are most clearly two-valued
    let mut best = (f64::MIN, 0usize);
    let mut means = vec![0.0; nb];
    let mut best_means = vec![0.0; nb];
    for ph in 0..m {
        for (k, mk) in means.iter_mut().enumerate() {
            // the bit's middle samples: its edges are where the phase is wrong first
            *mk = (1..m - 1).map(|i| ring[(ph + k * m + i) % ns]).sum::<f64>() / (m - 2) as f64;
        }
        let (lo, hi) = means.iter().fold((f64::MAX, f64::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let mid = 0.5 * (lo + hi);
        let score = means.iter().map(|&v| (v - mid).abs()).sum::<f64>();
        if score > best.0 {
            best = (score, ph);
            best_means.copy_from_slice(&means);
        }
    }
    // the ring's own two levels (blur leaves a short black segment greyer than the dot):
    // two means, from the dot's black and the paper's white
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..4 {
        let mid = 0.5 * (lo + hi);
        let (mut s0, mut n0, mut s1, mut n1) = (0.0, 0, 0.0, 0);
        for &v in &best_means {
            if v < mid {
                (s0, n0) = (s0 + v, n0 + 1);
            } else {
                (s1, n1) = (s1 + v, n1 + 1);
            }
        }
        if n0 == 0 || n1 == 0 {
            return None;
        }
        (lo, hi) = (s0 / n0 as f64, s1 / n1 as f64);
    }
    let span_levels = hi - lo;
    if span_levels < 0.35 {
        return None;
    }
    let mid = 0.5 * (lo + hi);
    // a bit is doubtful (unread, an erasure for the table) when its middle samples are not clearly
    // one level
    let (mut word, mut erased) = (0u32, 0u32);
    for (k, &mk) in best_means.iter().enumerate() {
        let span = |i: usize| ring[(best.1 + k * m + i) % ns];
        let (slo, shi) = (1..m - 1).map(span).fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(v), b.max(v)));
        if mk < mid {
            word |= 1 << k;
        }
        if (mk - mid).abs() < 0.2 * span_levels || shi - slo > 0.6 * span_levels {
            erased |= 1 << k;
        }
    }
    let d = table.decode_erased(word, erased)?;
    // observed bit k is the marker's bit (k + rotation): the marker's bit 0 starts at observed bit k0
    let k0 = (nb - d.rotation as usize) % nb;
    // the phase is a whole sample (360/(N·SAMPLES_PER_BIT) degrees): refine it with the ring's own
    // black/white edges, each where the samples cross the middle level near its nominal place
    let truth = rotate(table.words()[d.id as usize], d.rotation, table.bits());
    let mut shifts: Vec<f64> = Vec::with_capacity(nb);
    for k in 0..nb {
        let (prev, cur) = ((truth >> ((k + nb - 1) % nb)) & 1, (truth >> k) & 1);
        if prev == cur {
            continue;
        }
        let nominal = (best.1 + k * m) as f64; // in samples; sample j sits at j + 0.5
        let mut found: Option<f64> = None;
        for o in 0..m as isize {
            let j = (best.1 + k * m) as isize - (m as isize) / 2 + o;
            let (a, b) = (ring[j.rem_euclid(ns as isize) as usize], ring[(j + 1).rem_euclid(ns as isize) as usize]);
            if (a - mid) * (b - mid) <= 0.0 && a != b {
                let x = j as f64 + 0.5 + (mid - a) / (b - a);
                if found.is_none_or(|f| (x - nominal).abs() < (f - nominal).abs()) {
                    found = Some(x);
                }
            }
        }
        if let Some(x) = found {
            shifts.push(x - nominal);
        }
    }
    let shift = if shifts.is_empty() { 0.0 } else { median(&mut shifts) };
    let t0 = 2.0 * PI * ((best.1 + k0 * m) as f64 + shift) / ns as f64;
    let [x0, y0] = e.at(1.0, t0);
    let rotation = (y0 - e.cy).atan2(x0 - e.cx).to_degrees().rem_euclid(360.0);
    let mut angle = e.phi.to_degrees().rem_euclid(180.0);
    if angle > 90.0 {
        angle -= 180.0;
    }
    Some(RingMarker { id: d.id, x: e.cx, y: e.cy, a: e.a, b: e.b, angle, rotation, corrected: d.corrected, contrast })
}

#[cfg(test)]
mod tests {
    use super::*;

    type M3 = [[f64; 3]; 3];

    fn mul(a: &M3, b: &M3) -> M3 {
        let mut c = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        c
    }

    fn inv(m: &M3) -> M3 {
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let (a, b) = ((j + 1) % 3, (j + 2) % 3);
                let (c, d) = ((i + 1) % 3, (i + 2) % 3);
                r[i][j] = (m[a][c] * m[b][d] - m[a][d] * m[b][c]) / det;
            }
        }
        r
    }

    fn apply(h: &M3, x: f64, y: f64) -> [f64; 2] {
        let w = h[2][0] * x + h[2][1] * y + h[2][2];
        [(h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w]
    }

    /// Rotation by `ang` about the unit axis `k`.
    fn rot(k: [f64; 3], ang: f64) -> M3 {
        let (s, c) = ang.sin_cos();
        let v = 1.0 - c;
        let [x, y, z] = k;
        [
            [c + x * x * v, x * y * v - z * s, x * z * v + y * s],
            [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
            [z * x * v - y * s, z * y * v + x * s, c + z * z * v],
        ]
    }

    /// A camera view of a marker: the homography marker mm -> image px and the image size.
    struct View {
        hom: M3,
        w: usize,
        h: usize,
    }

    const F: f64 = 1500.0;

    /// The marker seen by a camera of focal length F at the distance where
    /// its dot is `dot_px` across face-on, tilted by `tilt` degrees about the
    /// in-plane axis at `axis` degrees, turned by `spin` degrees in its plane,
    /// its centre `sub` px off the middle of the image.
    fn view(dot_px: f64, tilt: f64, axis: f64, spin: f64, sub: [f64; 2]) -> View {
        let z = F * 2.0 * DOT_R / dot_px;
        let ax = axis.to_radians();
        let r = mul(&rot([ax.cos(), ax.sin(), 0.0], tilt.to_radians()), &rot([0.0, 0.0, 1.0], spin.to_radians()));
        let half = (F * 12.5 / (z - 12.5)).ceil() as usize + 8;
        let (w, h) = (2 * half, 2 * half);
        let k = [[F, 0.0, half as f64 + sub[0]], [0.0, F, half as f64 + sub[1]], [0.0, 0.0, 1.0]];
        let rt = [[r[0][0], r[0][1], 0.0], [r[1][0], r[1][1], 0.0], [r[2][0], r[2][1], z]];
        View { hom: mul(&k, &rt), w, h }
    }

    /// 0 black .. 1 white at marker (x, y) mm; `word` as printed (bit i = segment i).
    fn marker_value(x: f64, y: f64, word: u32, bits: u32, bg: f64) -> f64 {
        let r = x.hypot(y);
        if r < DOT_R {
            0.0
        } else if r < GAP_R {
            1.0
        } else if r < RING_R {
            let a = y.atan2(x).rem_euclid(2.0 * PI);
            let i = ((a / (2.0 * PI / bits as f64)) as u32).min(bits - 1);
            if word >> i & 1 == 1 { 0.0 } else { 1.0 }
        } else if r < 11.5 {
            1.0
        } else {
            bg
        }
    }

    /// Supersampled render (`ss` x `ss` per pixel, pixel centres on the integers).
    fn render(v: &View, word: u32, bits: u32, ss: usize) -> Vec<f64> {
        let hi = inv(&v.hom);
        let mut img = vec![0.0; v.w * v.h];
        img.par_chunks_mut(v.w).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let mut acc = 0.0;
                for i in 0..ss {
                    for j in 0..ss {
                        let px = x as f64 - 0.5 + (j as f64 + 0.5) / ss as f64;
                        let py = y as f64 - 0.5 + (i as f64 + 0.5) / ss as f64;
                        let [mx, my] = apply(&hi, px, py);
                        acc += marker_value(mx, my, word, bits, 0.45);
                    }
                }
                *o = acc / (ss * ss) as f64;
            }
        });
        img
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn gauss(&mut self) -> f64 {
            let (u, v) = (self.next().max(1e-12), self.next());
            (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
        }
    }

    fn blur(img: &mut [f64], w: usize, h: usize, sigma: f64) {
        if sigma <= 0.0 {
            return;
        }
        let r = (3.0 * sigma).ceil() as isize;
        let k: Vec<f64> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp()).collect();
        let ks: f64 = k.iter().sum();
        let mut tmp = img.to_vec();
        for y in 0..h {
            for x in 0..w {
                let mut a = 0.0;
                for (i, kv) in k.iter().enumerate() {
                    let xx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                    a += kv * img[y * w + xx];
                }
                tmp[y * w + x] = a / ks;
            }
        }
        for y in 0..h {
            for x in 0..w {
                let mut a = 0.0;
                for (i, kv) in k.iter().enumerate() {
                    let yy = (y as isize + i as isize - r).clamp(0, h as isize - 1) as usize;
                    a += kv * tmp[yy * w + x];
                }
                img[y * w + x] = a / ks;
            }
        }
    }

    /// To luma: black 25, white 225, illumination falling by `gradient`
    /// across the image, Gaussian blur, noise of `noise` luma.
    fn finish(mut img: Vec<f64>, w: usize, h: usize, blur_sigma: f64, noise: f64, gradient: f64, seed: u64) -> Vec<u8> {
        for y in 0..h {
            for x in 0..w {
                let g = 1.0 - gradient * (x as f64 / w as f64 * 0.7 + y as f64 / h as f64 * 0.3);
                img[y * w + x] = (25.0 + 200.0 * img[y * w + x]) * g;
            }
        }
        blur(&mut img, w, h, blur_sigma);
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        img.iter().map(|&v| (v + noise * rng.gauss()).round().clamp(0.0, 255.0) as u8).collect()
    }

    /// The centre of the dot's image (the conic H^-T C H^-1 of the circle of radius DOT_R).
    fn true_centre(h: &M3) -> [f64; 2] {
        let hi = inv(h);
        let c = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -DOT_R * DOT_R]];
        let hit = [[hi[0][0], hi[1][0], hi[2][0]], [hi[0][1], hi[1][1], hi[2][1]], [hi[0][2], hi[1][2], hi[2][2]]];
        let q = mul(&mul(&hit, &c), &hi);
        let det = q[0][0] * q[1][1] - q[0][1] * q[1][0];
        [(-q[0][2] * q[1][1] + q[1][2] * q[0][1]) / det, (-q[1][2] * q[0][0] + q[0][2] * q[1][0]) / det]
    }

    fn table() -> &'static CodeTable {
        CodeTable::builtin()
    }

    fn detect(img: &[u8], w: usize, h: usize) -> Vec<RingMarker> {
        let mut det = RingDetector::new(table());
        let mut out = Vec::new();
        det.detect(img, w, h, w, &RingParams::default(), &mut out);
        out
    }

    /// Views of dots of 10 px and more missed in `centre_with_noise_blur_and_gradient` (of 168).
    const MISSED_NOISY: usize = 6;

    /// The phone's frame: the detector's windows and sizes are scaled to it.
    const FW: usize = 1920;
    const FH: usize = 1440;

    /// A small rendered view pasted into a 1920 x 1440 frame of its own
    /// background; returns the frame and where the view's (0, 0) went.
    fn in_frame(img: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
        let (ox, oy) = (FW / 2 - w / 2 + 3, FH / 2 - h / 2 + 5);
        let mut frame = vec![img[0]; FW * FH];
        for y in 0..h {
            frame[(oy + y) * FW + ox..(oy + y) * FW + ox + w].copy_from_slice(&img[y * w..(y + 1) * w]);
        }
        (frame, ox, oy)
    }

    struct Shot {
        dot_px: f64,
        tilt: f64,
        axis: f64,
        spin: f64,
        sub: [f64; 2],
        blur: f64,
        noise: f64,
        gradient: f64,
        seed: u64,
    }

    impl Shot {
        fn new(dot_px: f64, tilt: f64) -> Shot {
            Shot { dot_px, tilt, axis: 30.0, spin: 0.0, sub: [0.31, -0.17], blur: 0.0, noise: 0.0, gradient: 0.0, seed: 1 }
        }

        /// Render the marker with `word` (as printed), detect; the markers and the centre error of the first.
        fn run(&self, word: u32) -> (Vec<RingMarker>, f64, View) {
            let v = view(self.dot_px, self.tilt, self.axis, self.spin, self.sub);
            let ss = if self.dot_px > 30.0 { 4 } else { 8 };
            let raw = render(&v, word, table().bits(), ss);
            let img = finish(raw, v.w, v.h, self.blur, self.noise, self.gradient, self.seed);
            let (frame, ox, oy) = in_frame(&img, v.w, v.h);
            let mut out = detect(&frame, FW, FH);
            for m in &mut out {
                m.x -= ox as f64;
                m.y -= oy as f64;
            }
            let c = true_centre(&v.hom);
            let err = out.first().map_or(f64::NAN, |m| (m.x - c[0]).hypot(m.y - c[1]));
            (out, err, v)
        }
    }

    #[test]
    fn builtin_table_is_the_json_and_holds_its_distance() {
        let t = table();
        let v: serde_json::Value = serde_json::from_str(CODES_JSON).unwrap();
        assert_eq!(t.bits() as u64, v["bits"].as_u64().unwrap());
        assert_eq!(t.len() as u64, v["count"].as_u64().unwrap());
        assert!(t.min_distance() >= 4);
        let n = t.bits();
        for (i, &a) in t.words().iter().enumerate() {
            for (j, &b) in t.words().iter().enumerate().skip(i + 1) {
                let d = (0..n).map(|r| (a ^ rotate(b, r, n)).count_ones()).min().unwrap();
                assert!(d >= t.min_distance(), "{i} {j}: {d}");
            }
        }
        assert!(CodeTable::from_json("{}").is_err());
        assert!(CodeTable::new(6, 3, vec![0b000111, 0b001110]).is_err()); // a rotation of the first
    }

    /// The word read the other way round the ring.
    fn mirror(w: u32, n: u32) -> u32 {
        (0..n).fold(0, |m, i| m | ((w >> i) & 1) << (n - 1 - i))
    }

    #[test]
    fn the_table_refuses_what_it_cannot_be_sure_of() {
        // exhaustively, as the detector decodes: every id and rotation read with up to 3 wrong bits,
        // or up to 2 wrong bits and one doubtful bit (read either way): the right id at the right
        // rotation or nothing; one doubtful bit alone is always read. The same reads of the mirrored
        // marker: nothing when exact, with one wrong bit or with one doubtful bit (counted beyond that)
        let t = table();
        let n = t.bits();
        let (mut right, mut nothing, mut m_1w1d, mut m_2w, mut m_3w) = (0u32, 0u32, 0u32, 0u32, 0u32);
        let mut wrongs = vec![0u32];
        for a in 0..n {
            wrongs.push(1 << a);
            for b in a + 1..n {
                wrongs.push(1 << a | 1 << b);
                for c in b + 1..n {
                    wrongs.push(1 << a | 1 << b | 1 << c);
                }
            }
        }
        for (id, &w) in t.words().iter().enumerate() {
            for r in 0..n {
                let q = rotate(w, r, n);
                let qm = rotate(mirror(w, n), r, n);
                let want = Some((id as u32, r));
                assert_eq!(t.decode(q), Some(Decoded { id: id as u32, rotation: r, corrected: 0 }));
                for &wr in &wrongs {
                    let nw = wr.count_ones();
                    for dbt in std::iter::once(None).chain((0..n).map(Some)) {
                        if dbt.is_some() && nw == 3 {
                            continue;
                        }
                        for v in 0..2u32 {
                            let (x, xm, erased) = match dbt {
                                None if v == 1 => continue,
                                None => (q ^ wr, qm ^ wr, 0),
                                Some(d) => ((q ^ wr) & !(1 << d) | v << d, (qm ^ wr) & !(1 << d) | v << d, 1 << d),
                            };
                            let got = t.decode_erased(x, erased).map(|d| (d.id, d.rotation));
                            assert!(got.is_none() || got == want, "id {id} r {r} wrong {wr:b} doubtful {dbt:?}: {got:?}");
                            if nw == 0 {
                                assert_eq!(got, want, "id {id} r {r} doubtful {dbt:?}");
                            }
                            if got.is_some() { right += 1 } else { nothing += 1 }
                            if t.decode_erased(xm, erased).is_some() {
                                assert!(nw + dbt.is_some() as u32 >= 2, "mirrored read decoded: wrong {wr:b} doubtful {dbt:?}");
                                match (nw, dbt.is_some()) {
                                    (1, true) => m_1w1d += 1,
                                    (2, _) => m_2w += 1,
                                    _ => m_3w += 1,
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!(
            "table: exhaustive reads: right {right}, nothing {nothing}, another id or turn 0; mirrored reads giving a marker: none exact, with one wrong or one doubtful bit; one wrong + one doubtful {m_1w1d}, two wrong {m_2w}, three wrong {m_3w}"
        );
    }

    #[test]
    fn centre_is_exact_without_noise() {
        // every size, every tilt: the error against the conic's own centre
        let mut worst: f64 = 0.0;
        for &d in &[8.0, 10.0, 14.0, 20.0, 30.0, 45.0, 60.0] {
            for &tilt in &[0.0, 30.0, 45.0, 60.0] {
                for (i, &axis) in [0.0, 37.0, 90.0].iter().enumerate() {
                    let mut s = Shot::new(d, tilt);
                    s.axis = axis;
                    s.spin = 11.0 + 47.0 * i as f64;
                    s.sub = [0.1 + 0.27 * i as f64, 0.43 - 0.2 * i as f64];
                    let (out, err, _) = s.run(t_word(3));
                    assert_eq!(out.len(), 1, "{d} px, tilt {tilt}°, axis {axis}°: not found");
                    assert_eq!(out[0].id as usize, tid(3), "{d} px {tilt}°");
                    worst = worst.max(err);
                    assert!(err <= 0.05, "{d} px, tilt {tilt}°, axis {axis}°: centre off by {err:.4} px");
                }
            }
        }
        eprintln!("noise-free: worst centre error {worst:.4} px");
    }

    /// An id of the table (any number, wrapped to the table's size: the tests do not depend on it).
    fn tid(id: usize) -> usize {
        id % table().len()
    }

    fn t_word(id: usize) -> u32 {
        table().words()[tid(id)]
    }

    #[test]
    fn centre_with_noise_blur_and_gradient() {
        // per size and tilt, the worst of 6 views (blur 0.8 to 1.6 px, noise 4, illumination falling 40 % across)
        let mut report = String::new();
        let mut fails = Vec::new();
        let mut errs = Vec::new();
        let (mut seen10, mut missed10, mut missed_flat) = (0, 0, 0);
        for &d in &[8.0, 10.0, 12.0, 14.0, 20.0, 30.0, 45.0, 60.0] {
            report += &format!("{d:>4} px:");
            for &tilt in &[0.0, 30.0, 45.0, 60.0] {
                let (mut worst, mut missed) = (0.0f64, 0);
                for seed in 0..6u64 {
                    let mut s = Shot::new(d, tilt);
                    s.axis = 20.0 + 50.0 * seed as f64;
                    s.spin = 7.0 + 100.0 * seed as f64;
                    s.blur = 0.8 + 0.16 * seed as f64;
                    s.noise = 4.0;
                    s.gradient = 0.4;
                    s.seed = seed + 10;
                    s.sub = [0.17 * seed as f64 % 1.0, 0.37];
                    let (out, err, _) = s.run(t_word(5));
                    assert!(out.iter().all(|m| m.id as usize == tid(5)), "{d} px {tilt}°: another id");
                    if d >= 10.0 {
                        seen10 += 1;
                    }
                    if out.is_empty() {
                        missed += 1;
                        if d >= 10.0 {
                            missed10 += 1;
                            if tilt <= 30.0 || d >= 20.0 {
                                missed_flat += 1;
                            }
                        }
                        continue;
                    }
                    worst = worst.max(err);
                    if d >= 10.0 {
                        errs.push(err);
                        // 0.15 px, but at 60° a dot under 20 px under the heaviest blur is at the limit
                        if err > if tilt >= 60.0 && d < 20.0 { 0.18 } else { 0.15 } {
                            fails.push(format!("{d} px {tilt}° seed {seed}: {err:.3} px"));
                        }
                    }
                }
                report += &format!("  {tilt:>2}°: {worst:.3}{}", if missed > 0 { format!(" ({missed} missed)") } else { String::new() });
            }
            report += "
";
        }
        errs.sort_by(f64::total_cmp);
        eprintln!(
            "centre error, worst px per size and tilt, noise 4, blur 0.8-1.6, gradient 40 %:
{report}             dots >= 10 px: median {:.4} px, worst {:.4} px; missed {missed10} of {seen10}",
            errs[errs.len() / 2],
            errs[errs.len() - 1]
        );
        assert!(fails.is_empty(), "{fails:?}");
        // the misses are small dots at 45° and 60° under this blur; none up to 30°, none from 20 px
        assert_eq!(missed_flat, 0, "a dot of 10 px or more at 30° or less, or of 20 px or more, missed");
        assert!(missed10 <= MISSED_NOISY, "missed {missed10} of {seen10} views of dots >= 10 px");
    }

    #[test]
    fn every_id_decodes_at_every_rotation() {
        let t = table();
        let n = t.bits();
        let mut worst_turn: f64 = 0.0;
        for id in 0..t.len() {
            for r in 0..n {
                let mut s = Shot::new(16.0, 35.0);
                s.spin = r as f64 * 360.0 / n as f64 + 5.0 + id as f64;
                s.axis = 13.0 * id as f64;
                s.blur = 0.7;
                s.noise = 2.0;
                s.seed = (id * 100 + r as usize) as u64;
                let (out, _, v) = s.run(t_word(id));
                assert_eq!(out.len(), 1, "id {id} rotation {r}");
                assert_eq!((out[0].id, out[0].corrected), (id as u32, 0), "id {id} rotation {r}");
                // where the marker's +x points in the image
                let c = apply(&v.hom, 0.0, 0.0);
                let px = apply(&v.hom, 1.0, 0.0);
                let want = (px[1] - c[1]).atan2(px[0] - c[0]).to_degrees().rem_euclid(360.0);
                let diff = ((out[0].rotation - want + 540.0) % 360.0 - 180.0).abs();
                worst_turn = worst_turn.max(diff);
            }
        }
        eprintln!("every id at every rotation (16 px, 35°): worst rotation error {worst_turn:.2}°");
        assert!(worst_turn < 0.4, "rotation off by {worst_turn:.2}°");
    }

    #[test]
    fn one_or_two_flipped_bits_are_refused() {
        // a printed ring with one or two segments the wrong colour is not corrected: nothing, never
        // another id
        let t = table();
        let n = t.bits();
        for id in [0usize, 7, t.len() - 1].map(tid) {
            let w = t_word(id);
            for a in 0..n {
                let mut s = Shot::new(18.0, 20.0);
                s.spin = 3.0 * a as f64;
                s.noise = 2.0;
                s.blur = 0.7;
                let (out, _, _) = s.run(w ^ 1 << a);
                assert!(out.is_empty(), "id {id} bit {a}: {:?}", out);
                for b in (a + 1..n).step_by(3) {
                    let (out, _, _) = s.run(w ^ 1 << a ^ 1 << b);
                    assert!(out.is_empty(), "id {id} bits {a} {b}: {:?}", out);
                }
            }
        }
    }

    /// A saturated stripe of Gaussian cross-section, sigma 1 to 4 px, at an angle, anywhere across the marker.
    fn stripe(img: &mut [u8], v: &View, k: u64, dot_px: f64) {
        let ang = (k as f64 * 37.0).to_radians();
        let off = (k as f64 / 23.0 - 0.5) * 2.0 * dot_px * 1.8;
        stripe_at(img, v, ang, off, 1.0 + (k % 4) as f64);
    }

    /// A saturated stripe of Gaussian cross-section `sigma` px at angle `ang`, `off` px from the view's middle.
    fn stripe_at(img: &mut [u8], v: &View, ang: f64, off: f64, sigma: f64) {
        let (cx, cy) = (v.w as f64 / 2.0, v.h as f64 / 2.0);
        for y in 0..v.h {
            for x in 0..v.w {
                let dd = (x as f64 - cx) * ang.sin() - (y as f64 - cy) * ang.cos() - off;
                let g = (-dd * dd / (2.0 * sigma * sigma)).exp();
                let p = &mut img[y * v.w + x];
                *p = (*p as f64 * (1.0 - g) + 255.0 * g).round() as u8;
            }
        }
    }

    #[test]
    fn a_mirrored_marker_is_no_marker() {
        let t = table();
        for id in 0..t.len() {
            for k in 0..4u64 {
                let mut s = Shot::new(18.0, 15.0 * k as f64);
                s.spin = 37.0 * k as f64 + 11.0 * id as f64;
                s.noise = 2.0;
                s.blur = 0.7;
                s.seed = k;
                let v = view(s.dot_px, s.tilt, s.axis, s.spin, s.sub);
                let img = finish(render(&v, t_word(id), t.bits(), 4), v.w, v.h, s.blur, s.noise, 0.0, s.seed);
                let (frame, _, _) = in_frame(&img, v.w, v.h);
                assert_eq!(detect(&frame, FW, FH).len(), 1, "id {id} k {k}: the marker itself");
                // the same image seen in a mirror: every row reversed
                let flipped: Vec<u8> = frame.chunks(FW).flat_map(|row| row.iter().rev().copied()).collect();
                let out = detect(&flipped, FW, FH);
                assert!(out.is_empty(), "id {id} k {k}: the mirror image reads as {:?}", out);
            }
        }
    }

    #[test]
    fn a_wide_stripe_on_a_small_marker_gives_the_right_id_or_nothing() {
        // a stripe of sigma 4 px on dots of 8 to 10 px covers much of the ring and the gap: whatever it
        // does to the bits, never another id
        let (mut right, mut none) = (0, 0);
        for &d in &[8.0, 9.0, 10.0] {
            for id in 0..table().len() {
                for k in 0..12u64 {
                    let mut s = Shot::new(d, 20.0);
                    s.spin = 29.0 * k as f64 + 7.0 * id as f64;
                    let v = view(s.dot_px, s.tilt, s.axis, s.spin, s.sub);
                    let mut img = finish(render(&v, t_word(id), table().bits(), 6), v.w, v.h, 0.8, 2.0, 0.0, k);
                    // through the ring: 2.0 to 2.8 dot radii from the centre
                    let off = d / 2.0 * (2.0 + 0.8 * (k % 4) as f64 / 3.0) * if k % 2 == 0 { 1.0 } else { -1.0 };
                    stripe_at(&mut img, &v, (k as f64 * 31.0).to_radians(), off, 4.0);
                    let (frame, _, _) = in_frame(&img, v.w, v.h);
                    let out = detect(&frame, FW, FH);
                    assert!(out.iter().all(|m| m.id as usize == id), "{d} px id {id} k {k}: another id {:?}", out);
                    if out.is_empty() { none += 1 } else { right += 1 }
                }
            }
        }
        eprintln!("wide stripe (sigma 4 px) through the ring of 8-10 px dots: right id {right}, nothing {none}, another id 0");
    }

    #[test]
    fn a_laser_stripe_gives_the_right_id_or_nothing() {
        let (mut right, mut none) = (0, 0);
        for id in [1usize, 9, 16].map(tid) {
            for k in 0..24 {
                let mut s = Shot::new(20.0, 30.0);
                s.spin = 15.0 * k as f64;
                let v = view(s.dot_px, s.tilt, s.axis, s.spin, s.sub);
                let raw = render(&v, t_word(id), table().bits(), 6);
                let mut img = finish(raw, v.w, v.h, 0.8, 2.0, 0.0, k);
                stripe(&mut img, &v, k, s.dot_px);
                let (frame, _, _) = in_frame(&img, v.w, v.h);
                let out = detect(&frame, FW, FH);
                assert!(out.len() <= 1);
                match out.first() {
                    Some(m) => {
                        assert_eq!(m.id, id as u32, "stripe {k}: another id");
                        right += 1;
                    }
                    None => none += 1,
                }
            }
        }
        eprintln!("laser stripe across the marker: right id {right}, nothing {none}, another id 0");
        assert!(right > none, "the stripe should rarely hide the marker");
    }

    /// A 1280 x 960 luma image painted by `f`.
    fn paint(w: usize, h: usize, f: impl Fn(usize, usize) -> f64) -> Vec<u8> {
        let mut img = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                img.push(f(x, y).round().clamp(0.0, 255.0) as u8);
            }
        }
        img
    }

    #[test]
    fn no_marker_on_a_checker_with_aruco_like_blocks() {
        let (w, h) = (1280, 960);
        let mut rng = Rng(77);
        let sq = 64usize;
        let cells: Vec<u8> = (0..(w / sq + 1) * (h / sq + 1) * 36).map(|_| (rng.next() < 0.5) as u8).collect();
        let raw: Vec<f64> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let (cx, cy) = (x / sq, y / sq);
                let black = (cx + cy) % 2 == 0;
                if black {
                    return 0.0;
                }
                // a marker in the white square: black border, 4 x 4 random inner cells (6 x 6 with the border)
                let (u, v) = (x % sq, y % sq);
                let (m0, ms) = (8, 48);
                if u < m0 || v < m0 || u >= m0 + ms || v >= m0 + ms {
                    return 1.0;
                }
                let (i, j) = ((u - m0) / 8, (v - m0) / 8);
                if i == 0 || j == 0 || i == 5 || j == 5 {
                    return 0.0;
                }
                let k = ((cy * (w / sq + 1) + cx) * 36 + j * 6 + i) % cells.len();
                if cells[k] == 1 { 0.0 } else { 1.0 }
            })
            .collect();
        for (sigma, seed) in [(0.0, 1), (1.0, 2), (2.0, 3)] {
            let img = finish(raw.clone(), w, h, sigma, 3.0, 0.3, seed);
            let out = detect(&img, w, h);
            assert!(out.is_empty(), "checker, blur {sigma}: {:?}", out);
        }
    }

    #[test]
    fn no_marker_on_random_blobs_and_dots() {
        let (w, h) = (1280, 960);
        for seed in 0..4u64 {
            let mut rng = Rng(1000 + seed);
            let blobs: Vec<(f64, f64, f64, f64, f64)> = (0..600)
                .map(|_| {
                    (rng.next() * w as f64, rng.next() * h as f64, 2.0 + rng.next() * 30.0, 0.4 + 0.6 * rng.next(), rng.next() * 0.6)
                })
                .collect();
            let raw: Vec<f64> = (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as f64, (i / w) as f64);
                    let mut v: f64 = 1.0;
                    for &(bx, by, r, ratio, grey) in &blobs {
                        let (dx, dy) = (x - bx, (y - by) / ratio);
                        if dx * dx + dy * dy < r * r {
                            v = v.min(grey);
                        }
                    }
                    v
                })
                .collect();
            let img = finish(raw, w, h, 0.8, 3.0, 0.2, seed);
            let out = detect(&img, w, h);
            assert!(out.is_empty(), "blobs, seed {seed}: {:?}", out);
        }
    }

    #[test]
    fn no_marker_on_texture_noise() {
        let (w, h) = (1280, 960);
        for (seed, sigma) in [(5u64, 1.0), (6, 2.5), (7, 5.0)] {
            let mut rng = Rng(seed);
            let raw: Vec<f64> = (0..w * h).map(|_| rng.next()).collect();
            let mut raw = raw;
            blur(&mut raw, w, h, sigma);
            // stretch the smoothed noise back to the full range
            let (lo, hi) = raw.iter().fold((f64::MAX, f64::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            let raw: Vec<f64> = raw.iter().map(|&v| (v - lo) / (hi - lo)).collect();
            let img = finish(raw, w, h, 0.0, 2.0, 0.0, seed);
            let out = detect(&img, w, h);
            assert!(out.is_empty(), "noise sigma {sigma}: {:?}", out);
        }
        let flat = paint(640, 480, |_, _| 128.0);
        assert!(detect(&flat, 640, 480).is_empty());
    }

    #[test]
    fn decode_limits() {
        // smallest dot and largest tilt that still decode: 12 views each (spins and offsets), all must be found
        let t = table();
        let mut lines = String::new();
        for &tilt in &[0.0, 30.0, 45.0, 55.0, 60.0, 65.0, 70.0] {
            let mut row = format!("tilt {tilt:>2}°:");
            for &d in &[6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 16.0] {
                let mut ok = 0;
                for k in 0..12u64 {
                    let mut s = Shot::new(d, tilt);
                    s.spin = 31.0 * k as f64;
                    s.axis = 17.0 * k as f64;
                    s.sub = [0.13 * k as f64 % 1.0, 0.29 * k as f64 % 1.0];
                    s.blur = 0.8;
                    s.noise = 3.0;
                    s.seed = k;
                    let id = (k as usize * 5) % t.len();
                    let (out, _, _) = s.run(t_word(id));
                    assert!(out.iter().all(|m| m.id == id as u32), "{d} px {tilt}°: another id");
                    ok += out.iter().any(|m| m.id == id as u32) as u32;
                }
                row += &format!(" {d}px {ok:>2}/12");
            }
            lines += &row;
            lines += "\n";
        }
        eprintln!("decode rate, blur 0.8 px, noise 3:\n{lines}");
        // the requirement: dots of 10 px and more at tilts up to 60° always decode
        for &tilt in &[0.0, 30.0, 45.0, 60.0] {
            for k in 0..6u64 {
                let mut s = Shot::new(10.0, tilt);
                s.spin = 53.0 * k as f64;
                s.axis = 29.0 * k as f64;
                s.blur = 0.8;
                s.noise = 3.0;
                s.seed = 100 + k;
                let (out, _, _) = s.run(t_word(2));
                assert_eq!(out.len(), 1, "10 px, {tilt}°, k {k}");
            }
        }
    }

    #[test]
    fn markers_in_a_frame_with_their_ids_and_a_stride() {
        // several markers pasted into one larger frame with padding at the end of each row
        let (w, h, stride) = (900, 500, 912);
        let mut frame = vec![150u8; stride * h];
        let ids = [0usize, 4, 11, 17].map(tid);
        for (n, &id) in ids.iter().enumerate() {
            let s = Shot { dot_px: 14.0 + 4.0 * n as f64, tilt: 15.0 * n as f64, axis: 40.0, spin: 90.0 * n as f64, ..Shot::new(14.0, 0.0) };
            let v = view(s.dot_px, s.tilt, s.axis, s.spin, s.sub);
            let img = finish(render(&v, t_word(id), table().bits(), 4), v.w, v.h, 0.8, 2.0, 0.0, n as u64);
            let (ox, oy) = (40 + 210 * n, 60 + 40 * n);
            for y in 0..v.h {
                for x in 0..v.w {
                    frame[(oy + y) * stride + ox + x] = img[y * v.w + x];
                }
            }
        }
        let mut det = RingDetector::new(table());
        let mut out = Vec::new();
        det.detect(&frame, w, h, stride, &RingParams::default(), &mut out);
        let mut want = ids.to_vec();
        want.sort();
        assert_eq!(out.iter().map(|m| m.id as usize).collect::<Vec<_>>(), want);
        // the same detector again: same answer from the reused buffers
        let mut again = Vec::new();
        det.detect(&frame, w, h, stride, &RingParams::default(), &mut again);
        assert_eq!(out, again);
        // a frame too small, or a slice too short: nothing
        det.detect(&frame[..100], w, h, stride, &RingParams::default(), &mut again);
        assert!(again.is_empty());
    }
}

