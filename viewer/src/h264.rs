//! What a phone's decoder has to be told of an H.264 film so that it gives each picture as it comes: that none comes out of turn (`max_num_reorder_frames` 0 in the
//! SPS's VUI). The card's encoder does not write it, and a decoder that misses it holds pictures back until its store is full: 97 to 202 ms for nothing
//! (`research/ar/README.md`, "The way back"; `research/ar/promise.py` is the same in Python).

/// An FLV tag's worth of `ffmpeg`'s H.264: NAL units behind their lengths, as Annex B. `None` where the lengths run past the end.
pub fn annex_b(mut b: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(b.len() + 16);
    while !b.is_empty() {
        let (n, rest) = b.split_first_chunk::<4>()?;
        let (unit, rest) = rest.split_at_checked(u32::from_be_bytes(*n) as usize)?;
        out.extend([0, 0, 0, 1]);
        out.extend_from_slice(unit);
        b = rest;
    }
    Some(out)
}

/// The parameter sets of an `avcC` box, Annex B, each SPS with the promise in it.
pub fn parameter_sets(b: &[u8]) -> Option<Vec<u8>> {
    let mut at = 5;
    let mut out = Vec::new();
    for mask in [0x1F, 0xFF] {
        let count = b.get(at)? & mask;
        at += 1;
        for _ in 0..count {
            let n = usize::from(u16::from_be_bytes([*b.get(at)?, *b.get(at + 1)?]));
            let unit = b.get(at + 2..at + 2 + n)?;
            at += 2 + n;
            out.extend([0, 0, 0, 1]);
            if unit.first()? & 0x1F == 7 { out.extend(promised(unit)?) } else { out.extend_from_slice(unit) }
        }
    }
    Some(out)
}

/// Bits, most significant first.
struct Bits {
    b: Vec<bool>,
    at: usize,
}

impl Bits {
    fn u(&mut self, n: usize) -> Option<u32> {
        let v = self.b.get(self.at..self.at + n)?.iter().fold(0u32, |v, b| v << 1 | u32::from(*b));
        self.at += n;
        Some(v)
    }

    fn ue(&mut self) -> Option<u32> {
        let mut n = 0;
        while self.u(1)? == 0 {
            n += 1;
            if n > 31 {
                return None;
            }
        }
        Some(((1u64 << n) - 1) as u32 + self.u(n)?)
    }

    fn skip(&mut self, what: &str) -> Option<()> {
        for c in what.chars() {
            if c == 'e' { self.ue()? } else { self.u(c.to_digit(10)? as usize)? };
        }
        Some(())
    }
}

fn put_ue(out: &mut Vec<bool>, v: u32) {
    let v = u64::from(v) + 1;
    let n = 64 - v.leading_zeros();
    out.extend(std::iter::repeat_n(false, n as usize - 1));
    out.extend((0..n).rev().map(|i| v >> i & 1 == 1));
}

/// Without the bytes put in so that no start code shows.
fn bare(unit: &[u8]) -> Vec<u8> {
    let (mut out, mut zeros) = (Vec::with_capacity(unit.len()), 0);
    for &x in unit {
        if zeros >= 2 && x == 3 {
            zeros = 0;
            continue;
        }
        out.push(x);
        zeros = if x == 0 { zeros + 1 } else { 0 };
    }
    out
}

/// Read to where an SPS says whether a VUI follows: the reader, and how many pictures it lets a decoder refer to.
fn to_vui(sps: &[u8]) -> Option<(Bits, u32)> {
    let mut r = Bits { b: bare(sps.get(1..)?).iter().flat_map(|x| (0..8).rev().map(move |i| x >> i & 1 == 1)).collect(), at: 0 };
    let profile = r.u(8)?;
    r.u(16)?;
    r.ue()?;
    if [100, 110, 122, 244, 44, 83, 86, 118, 128].contains(&profile) {
        if r.ue()? == 3 {
            r.u(1)?;
        }
        r.skip("ee1")?;
        if r.u(1)? == 1 {
            return None; // scaling lists: the card's encoder writes none
        }
    }
    r.ue()?;
    match r.ue()? {
        0 => {
            r.ue()?;
        }
        1 => {
            r.skip("1ee")?;
            for _ in 0..r.ue()? {
                r.ue()?;
            }
        }
        _ => {}
    }
    let held = r.ue()?;
    r.skip("1ee")?;
    if r.u(1)? == 0 {
        r.u(1)?;
    }
    r.u(1)?;
    if r.u(1)? == 1 {
        r.skip("eeee")?;
    }
    Some((r, held))
}

/// Over a VUI to just before it speaks of pictures out of turn.
fn over_vui(r: &mut Bits) -> Option<()> {
    if r.u(1)? == 1 && r.u(8)? == 255 {
        r.u(32)?;
    }
    if r.u(1)? == 1 {
        r.u(1)?;
    }
    if r.u(1)? == 1 {
        r.u(4)?;
        if r.u(1)? == 1 {
            r.u(24)?;
        }
    }
    if r.u(1)? == 1 {
        r.skip("ee")?;
    }
    if r.u(1)? == 1 {
        r.u(32)?;
        r.u(32)?;
        r.u(1)?;
    }
    let mut timed = false;
    for _ in 0..2 {
        if r.u(1)? == 1 {
            timed = true;
            let n = r.ue()? + 1;
            r.u(8)?;
            for _ in 0..n {
                r.skip("ee1")?;
            }
            r.u(20)?;
        }
    }
    if timed {
        r.u(1)?;
    }
    r.u(1).map(|_| ())
}

/// The SPS with the promise in it.
fn promised(sps: &[u8]) -> Option<Vec<u8>> {
    let (mut r, held) = to_vui(sps)?;
    let there = r.at;
    let mut out;
    if r.u(1)? == 1 {
        over_vui(&mut r)?;
        out = r.b[..r.at].to_vec();
    } else {
        out = r.b[..there].to_vec();
        out.push(true);
        out.extend([false; 8]); // a VUI that says nothing else
    }
    // it speaks of them; motion goes over the picture's edge; bytes a picture, bits a block, how far a movement goes: no limit worth telling; then the promise
    out.extend([true, true]);
    for v in [0, 0, 16, 16, 0, held.max(1)] {
        put_ue(&mut out, v);
    }
    out.push(true);
    out.resize(out.len().next_multiple_of(8), false);
    let (mut safe, mut zeros) = (vec![sps[0]], 0);
    for x in out.chunks(8).map(|b| b.iter().fold(0u8, |v, b| v << 1 | u8::from(*b))) {
        if zeros >= 2 && x <= 3 {
            safe.push(3);
            zeros = 0;
        }
        safe.push(x);
        zeros = if x == 0 { zeros + 1 } else { 0 };
    }
    Some(safe)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(hex: &str) -> Vec<u8> {
        hex.as_bytes().chunks(2).map(|h| u8::from_str_radix(std::str::from_utf8(h).unwrap(), 16).unwrap()).collect()
    }

    /// What an RTX 5060 Ti's encoder writes for 1152 x 1152 (`h264_nvenc`, high profile), and that with the promise as `research/ar/promise.py` puts it in.
    const BOX: &str = "01640028ffe1002a67640028ac2b20090048d80b5020201400000fa00003a9838000003d09000003016e360bbca23e38549001000468eb8f2cfdf8f800";
    const PROMISED: &str = "67640028ac2b20090048d80b5020201400000fa00003a9838000003d09000003016e360bbca23e1108c9";

    #[test]
    fn the_promise_is_put_into_what_the_card_writes() {
        let sets = parameter_sets(&bytes(BOX)).unwrap();
        let want = [&[0, 0, 0, 1][..], &bytes(PROMISED), &[0, 0, 0, 1], &bytes("68eb8f2c")].concat();
        assert_eq!(sets, want);
        // once more changes nothing: it is read as it is written
        assert_eq!(promised(&bytes(PROMISED)).unwrap().len(), bytes(PROMISED).len());
        for cut in 0..bytes(BOX).len() - 4 {
            assert!(parameter_sets(&bytes(BOX)[..cut]).is_none(), "{cut}");
        }
    }

    #[test]
    fn units_come_from_behind_their_lengths() {
        assert_eq!(annex_b(&[0, 0, 0, 2, 9, 8, 0, 0, 0, 1, 7]).unwrap(), [0, 0, 0, 1, 9, 8, 0, 0, 0, 1, 7]);
        assert!(annex_b(&[0, 0, 0, 3, 9, 8]).is_none() && annex_b(&[0, 0]).is_none());
        assert!(annex_b(&[]).unwrap().is_empty());
    }
}
