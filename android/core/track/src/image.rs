//! Grey pictures: a pyramid of them, the mask of what must not be seen, and
//! corners worth following.

use rayon::prelude::*;

/// A place `i` past an edge of `n` pixels, mirrored about the edge pixel.
#[inline]
pub fn mirrored(i: isize, n: usize) -> usize {
    let n = n as isize;
    if (0..n).contains(&i) {
        return i as usize;
    }
    let period = 2 * (n - 1).max(1);
    let i = i.rem_euclid(period);
    (if i < n { i } else { period - i }) as usize
}

/// Grey pixels by rows, a whole picture's or a piece's.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub w: usize,
    pub h: usize,
    pub px: &'a [u8],
}

impl View<'_> {
    /// Between four pixels, mirrored past the edges.
    #[inline]
    pub fn at(&self, x: f32, y: f32) -> f32 {
        let (fx, fy) = (x.floor(), y.floor());
        let (ax, ay) = (x - fx, y - fy);
        let (i, j) = (fx as isize, fy as isize);
        let g = |i, j| self.px[mirrored(j, self.h) * self.w + mirrored(i, self.w)] as f32;
        (g(i, j) * (1.0 - ax) + g(i + 1, j) * ax) * (1.0 - ay) + (g(i, j + 1) * (1.0 - ax) + g(i + 1, j + 1) * ax) * ay
    }

    /// The same where (`x`, `y`) and its three neighbours are known to be inside.
    #[inline]
    pub fn inside(&self, x: f32, y: f32) -> f32 {
        let (i, j) = (x as usize, y as usize);
        let (ax, ay) = (x - i as f32, y - j as f32);
        let k = j * self.w + i;
        let (a, b) = (&self.px[k..k + 2], &self.px[k + self.w..k + self.w + 2]);
        let (p, q) = (a[0] as f32, b[0] as f32);
        let (p, q) = (p + (a[1] as f32 - p) * ax, q + (b[1] as f32 - q) * ax);
        p + (q - p) * ay
    }
}

#[derive(Clone, Debug, Default)]
pub struct Grey {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl Grey {
    pub fn view(&self) -> View<'_> {
        View { w: self.w, h: self.h, px: &self.px }
    }

    pub fn row(&self, y: usize) -> &[u8] {
        &self.px[y * self.w..][..self.w]
    }

    /// Half the size, smoothed by 1 4 6 4 1 each way first.
    fn halved(&self) -> Grey {
        let (w, h) = (self.w.div_ceil(2), self.h.div_ceil(2));
        let mut px = vec![0u8; w * h];
        px.par_chunks_mut(w * 16).enumerate().for_each(|(part, out)| {
            let mut line = vec![0u16; self.w + 4];
            for (k, row) in out.chunks_mut(w).enumerate() {
                let y = 2 * (16 * part + k) as isize;
                let [a, b, c, d, e] = [-2, -1, 0, 1, 2].map(|i| self.row(mirrored(y + i, self.h)));
                for (((((o, a), b), c), d), e) in line[2..].iter_mut().zip(a).zip(b).zip(c).zip(d).zip(e) {
                    *o = *a as u16 + *e as u16 + 4 * (*b as u16 + *d as u16) + 6 * *c as u16;
                }
                for i in [-2isize, -1, self.w as isize, self.w as isize + 1] {
                    line[(i + 2) as usize] = line[mirrored(i, self.w) + 2];
                }
                for (o, s) in row.iter_mut().zip(line.windows(5).step_by(2)) {
                    let v = s[0] as u32 + s[4] as u32 + 4 * (s[1] as u32 + s[3] as u32) + 6 * s[2] as u32;
                    *o = ((v + 128) >> 8) as u8;
                }
            }
        });
        Grey { w, h, px }
    }
}

pub const LEVELS: usize = 3;

/// A picture, and it halved and halved again.
pub struct Pyramid(pub [Grey; LEVELS]);

impl Pyramid {
    pub fn of(grey: Grey) -> Pyramid {
        let a = grey.halved();
        let b = a.halved();
        Pyramid([grey, a, b])
    }
}

/// So far about its middle a [`Crop`] reaches at each level, px.
const REACH: usize = 16;
const ACROSS: usize = 2 * REACH + 1;

/// What of a picture is about a place at each level: enough for a piece of it to be warped into another view.
pub struct Crop {
    /// The first column and row, at each level.
    from: [[isize; 2]; LEVELS],
    px: [[u8; ACROSS * ACROSS]; LEVELS],
}

impl Crop {
    pub fn of(p: &Pyramid, uv: [f64; 2]) -> Crop {
        let mut o = Crop { from: [[0; 2]; LEVELS], px: [[0; ACROSS * ACROSS]; LEVELS] };
        for (level, g) in p.0.iter().enumerate() {
            let from = down(uv, level).map(|v| v.round() as isize - REACH as isize);
            let xs: [usize; ACROSS] = std::array::from_fn(|i| mirrored(from[0] + i as isize, g.w));
            for (j, row) in o.px[level].as_chunks_mut::<ACROSS>().0.iter_mut().enumerate() {
                let line = g.row(mirrored(from[1] + j as isize, g.h));
                *row = xs.map(|x| line[x]);
            }
            o.from[level] = from;
        }
        o
    }

    /// Its pixels at a level, and a place of that level's picture among them.
    #[inline]
    pub fn view(&self, level: usize, at: [f64; 2]) -> (View<'_>, [f64; 2]) {
        let f = self.from[level];
        (View { w: ACROSS, h: ACROSS, px: &self.px[level] }, [at[0] - f[0] as f64, at[1] - f[1] as f64])
    }
}

/// A place in the whole picture at a level of the pyramid.
#[inline]
pub fn down(uv: [f64; 2], level: usize) -> [f64; 2] {
    let s = 0.5f64.powi(level as i32);
    uv.map(|v| (v + 0.5) * s - 0.5)
}

/// Yes or no for each two by two pixels of a picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub on: Vec<bool>,
}

impl Mask {
    /// For a picture of `w` x `h`.
    pub fn new(w: usize, h: usize, on: bool) -> Mask {
        let (w, h) = (w.div_ceil(2), h.div_ceil(2));
        Mask { w, h, on: vec![on; w * h] }
    }

    /// On where any pixel of the whole picture's mask is not 0.
    pub fn of(w: usize, h: usize, px: &[u8]) -> Mask {
        let mut m = Mask::new(w, h, false);
        for (y, row) in px.chunks(w).enumerate() {
            let out = &mut m.on[y / 2 * m.w..][..m.w];
            for (o, p) in out.iter_mut().zip(row.chunks(2)) {
                *o |= p.iter().any(|v| *v != 0);
            }
        }
        m
    }

    /// At a pixel of the whole picture; `false` outside.
    #[inline]
    pub fn at(&self, x: isize, y: isize) -> bool {
        x >= 0 && y >= 0 && (x as usize / 2) < self.w && (y as usize / 2) < self.h && self.on[y as usize / 2 * self.w + x as usize / 2]
    }

    #[inline]
    pub fn near(&self, px: [f64; 2]) -> bool {
        self.at(px[0].round() as isize, px[1].round() as isize)
    }

    /// Off within `reach` pixels (of the whole picture, each way) of what is on in `other`.
    pub fn clear(&mut self, other: &Mask, reach: usize) {
        let (w, h, r) = (self.w, self.h, reach.div_ceil(2));
        // along the rows, then each row from those about it
        let mut wide = vec![false; w * h];
        let mut some = vec![false; h];
        for y in 0..h {
            let (row, out) = (&other.on[y * w..][..w], &mut wide[y * w..][..w]);
            let mut done = 0;
            for x in (0..w).filter(|&x| row[x]) {
                let (a, b) = (x.saturating_sub(r).max(done), (x + r + 1).min(w));
                if a < b {
                    out[a..b].fill(true);
                    done = b;
                }
                some[y] = true;
            }
        }
        if !some.contains(&true) {
            return;
        }
        self.on.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
            for q in (y.saturating_sub(r)..(y + r + 1).min(h)).filter(|&q| some[q]) {
                out.iter_mut().zip(&wide[q * w..][..w]).for_each(|(o, v)| *o &= !v);
            }
        });
    }

    /// Off within `reach` pixels of a place of the whole picture.
    pub fn clear_about(&mut self, px: [f64; 2], reach: f64) {
        let (cx, cy, r) = (0.5 * px[0] - 0.25, 0.5 * px[1] - 0.25, 0.5 * reach);
        let (y0, y1) = ((cy - r).ceil().max(0.0) as usize, (cy + r).floor().min(self.h as f64 - 1.0));
        if y1 < 0.0 {
            return;
        }
        for y in y0..=y1 as usize {
            let half = (r * r - (y as f64 - cy).powi(2)).max(0.0).sqrt();
            let (a, b) = ((cx - half).ceil().max(0.0) as usize, (cx + half).floor().min(self.w as f64 - 1.0));
            if b >= a as f64 {
                self.on[y * self.w + a..=y * self.w + b as usize].fill(false);
            }
        }
    }
}

/// The corners of the part of `g` from (`x0`, `y0`) on, `w` x `h`, where `clear`: the steepest `most` of them, `apart` from each
/// other, none less steep than a fiftieth of the steepest.
pub fn corners(g: &Grey, clear: &Mask, [x0, y0, w, h]: [usize; 4], most: usize, apart: f32) -> Vec<[f64; 2]> {
    if !(y0..y0 + h).step_by(2).any(|y| (x0..x0 + w).step_by(2).any(|x| clear.at(x as isize, y as isize))) {
        return Vec::new();
    }
    // the slopes' products about the part, a margin of two for their sums
    let (mw, mh) = (w + 4, h + 4);
    let mut p = vec![[0f32; 3]; mw * mh];
    for j in 0..mh {
        let y = (y0 + j) as isize - 2;
        let [a, b, c] = [-1, 0, 1].map(|d| g.row(mirrored(y + d, g.h)));
        for i in 0..mw {
            let x = (x0 + i) as isize - 2;
            let [l, m, r] = [-1, 0, 1].map(|d| mirrored(x + d, g.w));
            let v = |s: &[u8], k: usize| s[k] as f32;
            let dx = v(a, r) - v(a, l) + 2.0 * (v(b, r) - v(b, l)) + v(c, r) - v(c, l);
            let dy = v(c, l) - v(a, l) + 2.0 * (v(c, m) - v(a, m)) + v(c, r) - v(a, r);
            p[j * mw + i] = [dx * dx, dx * dy, dy * dy];
        }
    }
    let sum = |v: &[[f32; 3]]| v.iter().fold([0f32; 3], |s, a| [s[0] + a[0], s[1] + a[1], s[2] + a[2]]);
    let mut across = vec![[0f32; 3]; w * mh];
    for j in 0..mh {
        for i in 0..w {
            across[j * w + i] = sum(&p[j * mw + i..][..5]);
        }
    }
    let mut steep = vec![0f32; w * h];
    let mut top = 0f32;
    for j in 0..h {
        for i in 0..w {
            let [a, b, c] = sum(&[0, 1, 2, 3, 4].map(|d| across[(j + d) * w + i]));
            let (a, c) = (0.5 * a, 0.5 * c);
            let e = a + c - ((a - c) * (a - c) + b * b).sqrt();
            steep[j * w + i] = e;
            if clear.at((x0 + i) as isize, (y0 + j) as isize) {
                top = top.max(e);
            }
        }
    }
    let mut found: Vec<(f32, usize, usize)> = Vec::new();
    for j in 1..h - 1 {
        for i in 1..w - 1 {
            let e = steep[j * w + i];
            if e > 0.02 * top
                && clear.at((x0 + i) as isize, (y0 + j) as isize)
                && [j - 1, j, j + 1].iter().all(|r| steep[r * w + i - 1..=r * w + i + 1].iter().all(|v| *v <= e))
            {
                found.push((e, i, j));
            }
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.2, a.1).cmp(&(b.2, b.1))));
    let mut kept: Vec<[f64; 2]> = Vec::new();
    for (_, i, j) in found {
        let q = [(x0 + i) as f64, (y0 + j) as f64];
        if kept.iter().all(|k| (k[0] - q[0]).hypot(k[1] - q[1]) >= apart as f64) {
            kept.push(q);
            if kept.len() == most {
                break;
            }
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_halved_ramp_is_a_ramp_and_places_stay_where_they_are() {
        let g = Grey { w: 41, h: 30, px: (0..30).flat_map(|y| (0..41).map(move |x| (3 * x + 2 * y) as u8)).collect() };
        let p = Pyramid::of(g.clone());
        assert_eq!((p.0[1].w, p.0[1].h, p.0[2].w, p.0[2].h), (21, 15, 11, 8));
        // a pixel of the halved picture is centred on every second one of the whole
        assert_eq!(p.0[1].px[7 * 21 + 10], g.px[14 * 41 + 20]);
        let v = g.view();
        assert!((v.at(10.25, 7.5) - (3.0 * 10.25 + 15.0)).abs() < 1e-4 && (v.inside(10.25, 7.5) - v.at(10.25, 7.5)).abs() < 1e-4);
        assert_eq!((v.at(-2.0, 3.0), mirrored(-1, 5), mirrored(5, 5), mirrored(9, 5)), (v.at(2.0, 3.0), 1, 3, 1));
        // what is cut out of it is the same at every level, past its edges too
        let c = Crop::of(&p, [38.4, 3.2]);
        for (level, g) in p.0.iter().enumerate() {
            let at = down([38.4, 3.2], level);
            for d in [[0.0, 0.0], [-5.5, 3.25], [7.0, -4.0]] {
                let (v, q) = c.view(level, [at[0] + d[0], at[1] + d[1]]);
                assert!((v.at(q[0] as f32, q[1] as f32) - g.view().at((at[0] + d[0]) as f32, (at[1] + d[1]) as f32)).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn what_is_near_a_mask_is_cleared_and_no_more() {
        let mut px = vec![0u8; 100 * 60];
        px[30 * 100 + 41] = 255;
        let mut m = Mask::new(100, 60, true);
        m.clear(&Mask::of(100, 60, &px), 8);
        assert!(!m.near([41.0, 30.0]) && !m.near([49.0, 38.0]) && !m.near([33.0, 22.0]) && m.near([51.0, 30.0]) && m.near([41.0, 40.0]) && m.near([30.0, 30.0]));
        assert!(!m.at(-1, 5) && !m.at(100, 5) && m.at(99, 59));
        let mut m = Mask::new(100, 60, true);
        m.clear_about([50.0, 30.0], 10.0);
        assert!(!m.near([50.0, 38.0]) && m.near([50.0, 42.0]) && m.near([58.0, 38.0]) && !m.near([41.0, 30.0]));
        m.clear_about([-50.0, -30.0], 10.0);
    }

    #[test]
    fn corners_are_the_squares_corners_the_steepest_first() {
        let mut g = Grey { w: 200, h: 160, px: vec![40; 200 * 160] };
        for (x, y, v) in [(40, 40, 220), (120, 90, 120)] {
            for j in y..y + 30 {
                g.px[j * 200 + x..j * 200 + x + 30].fill(v);
            }
        }
        let mut clear = Mask::new(200, 160, true);
        let all = corners(&g, &clear, [0, 0, 200, 160], 100, 12.0);
        assert_eq!(all.len(), 8);
        for c in &all[..4] {
            assert!([40.0, 69.0].iter().any(|x| (c[0] - x).abs() < 2.0) && [40.0, 69.0].iter().any(|y| (c[1] - y).abs() < 2.0), "{c:?}");
        }
        clear.clear_about([40.0, 40.0], 12.0);
        assert_eq!(corners(&g, &clear, [0, 0, 200, 160], 100, 12.0).len(), 7);
        assert_eq!(corners(&g, &clear, [0, 0, 200, 160], 2, 12.0).len(), 2);
    }
}
