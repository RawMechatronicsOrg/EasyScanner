//! An MP4 of one video track, written as the samples come, without
//! re-encoding: what a host makes of a stream's access units
//! (docs/STREAM.md, "The capture the host writes"), as `MediaMuxer` makes a
//! phone's chunk. Each sample's presentation time is the frame's `ts_ns /
//! 1000`, µs, absolute (`video_pts` `sensor_timestamp_us`): the media
//! timeline starts at the first sample, and an empty edit of the first
//! sample's time puts it there on the movie's timeline, so a reader sees the
//! phone's times.
//!
//! Layout: `ftyp`, `mdat` (its 64-bit size patched in at the end), then
//! `moov`, written once the chunk is complete: the samples go straight to
//! the file, and only their sizes, times and key flags stay in memory.

use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::annexb::Codec;

/// The media and movie timescale: µs.
const TIMESCALE: u32 = 1_000_000;
/// `ftyp`'s length: its header, the major brand and version, four compatible brands.
const FTYP_BYTES: u64 = 8 + 8 + 4 * 4;
/// Where `mdat`'s 64-bit size is: after `ftyp`, its size field (4) and type (4).
const MDAT_SIZE_AT: u64 = FTYP_BYTES + 8;
/// Where the samples begin.
const MDAT_DATA_AT: u64 = FTYP_BYTES + 16;

pub struct Mp4Writer {
    out: BufWriter<File>,
    codec: Codec,
    w: u32,
    h: u32,
    config: Vec<u8>,
    sizes: Vec<u32>,
    pts_us: Vec<i64>,
    keys: Vec<u32>,
    data: u64,
}

fn boxed(ty: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(body.len() + 8);
    b.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    b.extend_from_slice(ty);
    b.extend_from_slice(body);
    b
}

/// A full box: version and flags before the body.
fn full(ty: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(body.len() + 4);
    b.push(version);
    b.extend_from_slice(&flags.to_be_bytes()[1..]);
    b.extend_from_slice(body);
    boxed(ty, &b)
}

/// The unity matrix of `mvhd` and `tkhd`.
fn matrix() -> Vec<u8> {
    [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000].iter().flat_map(|v| v.to_be_bytes()).collect()
}

impl Mp4Writer {
    /// A new file at `path` (which must not exist) for frames of `w` × `h`
    /// in `codec`, `config` the sample entry's `avcC` or `hvcC` payload.
    pub fn create(path: &Path, codec: Codec, w: u32, h: u32, config: Vec<u8>) -> io::Result<Mp4Writer> {
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut out = BufWriter::with_capacity(1 << 20, file);
        let brand: &[u8; 4] = if codec == Codec::Avc { b"avc1" } else { b"hvc1" };
        let mut ftyp = b"isom".to_vec();
        ftyp.extend_from_slice(&0x200u32.to_be_bytes());
        for b in [b"isom", b"iso2", brand, b"mp41"] {
            ftyp.extend_from_slice(b);
        }
        let ftyp = boxed(b"ftyp", &ftyp);
        debug_assert_eq!(ftyp.len() as u64, FTYP_BYTES);
        out.write_all(&ftyp)?;
        // mdat with a 64-bit size, patched at the end
        out.write_all(&1u32.to_be_bytes())?;
        out.write_all(b"mdat")?;
        out.write_all(&0u64.to_be_bytes())?;
        Ok(Mp4Writer { out, codec, w, h, config, sizes: Vec::new(), pts_us: Vec::new(), keys: Vec::new(), data: 0 })
    }

    /// One sample (NAL units behind their 4-byte lengths), presented at
    /// `pts_us`, later than the one before.
    pub fn add(&mut self, sample: &[u8], pts_us: i64, key: bool) -> io::Result<()> {
        if self.pts_us.last().is_some_and(|&p| pts_us <= p) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("a sample at {pts_us} µs after one at {:?}", self.pts_us.last())));
        }
        // a sample lasts until the next, a 32-bit count of µs: at most 71 minutes
        if let Some(&p) = self.pts_us.last()
            && pts_us.checked_sub(p).is_none_or(|d| d > u32::MAX as i64)
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("a sample at {pts_us} µs, more than an MP4's 32-bit duration after the one at {p}")));
        }
        self.out.write_all(sample)?;
        self.data += sample.len() as u64;
        self.sizes.push(sample.len() as u32);
        self.pts_us.push(pts_us);
        if key {
            self.keys.push(self.sizes.len() as u32);
        }
        Ok(())
    }

    pub fn samples(&self) -> usize {
        self.sizes.len()
    }

    /// `moov` written, `mdat`'s size patched, the file on the disk.
    pub fn finish(mut self) -> io::Result<()> {
        let n = self.sizes.len();
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "an MP4 without a sample"));
        }
        // each sample lasts until the next; the last as long as the one before
        let mut deltas: Vec<u32> = self.pts_us.windows(2).map(|w| (w[1] - w[0]) as u32).collect();
        deltas.push(deltas.last().copied().unwrap_or(33_333));
        let media: u64 = deltas.iter().map(|&d| d as u64).sum();
        let start = self.pts_us[0].max(0) as u64;
        let moov = self.moov(&deltas, media, start);
        self.out.write_all(&moov)?;
        self.out.flush()?;
        let f = self.out.get_mut();
        f.seek(SeekFrom::Start(MDAT_SIZE_AT))?;
        f.write_all(&(self.data + 16).to_be_bytes())?;
        f.sync_all()
    }

    fn moov(&self, deltas: &[u32], media: u64, start: u64) -> Vec<u8> {
        let total = start + media;
        let mut mvhd = Vec::new();
        mvhd.extend_from_slice(&[0u8; 16]); // creation, modification (v1: 64-bit each)
        mvhd.extend_from_slice(&TIMESCALE.to_be_bytes());
        mvhd.extend_from_slice(&total.to_be_bytes());
        mvhd.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
        mvhd.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
        mvhd.extend_from_slice(&[0u8; 10]);
        mvhd.extend_from_slice(&matrix());
        mvhd.extend_from_slice(&[0u8; 24]); // pre_defined
        mvhd.extend_from_slice(&2u32.to_be_bytes()); // next_track_ID

        let mut tkhd = Vec::new();
        tkhd.extend_from_slice(&[0u8; 16]);
        tkhd.extend_from_slice(&1u32.to_be_bytes()); // track_ID
        tkhd.extend_from_slice(&[0u8; 4]);
        tkhd.extend_from_slice(&total.to_be_bytes());
        tkhd.extend_from_slice(&[0u8; 8]);
        tkhd.extend_from_slice(&[0u8; 4]); // layer, alternate_group
        tkhd.extend_from_slice(&[0u8; 4]); // volume 0, reserved
        tkhd.extend_from_slice(&matrix());
        tkhd.extend_from_slice(&(self.w << 16).to_be_bytes());
        tkhd.extend_from_slice(&(self.h << 16).to_be_bytes());

        // an empty edit of the first sample's time, then the media from its start
        let mut elst = 2u32.to_be_bytes().to_vec();
        for (dur, time) in [(start, -1i64), (media, 0)] {
            elst.extend_from_slice(&dur.to_be_bytes());
            elst.extend_from_slice(&time.to_be_bytes());
            elst.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        }
        let edts = boxed(b"edts", &full(b"elst", 1, 0, &elst));

        let mut mdhd = Vec::new();
        mdhd.extend_from_slice(&[0u8; 16]);
        mdhd.extend_from_slice(&TIMESCALE.to_be_bytes());
        mdhd.extend_from_slice(&media.to_be_bytes());
        mdhd.extend_from_slice(&0x55c4u16.to_be_bytes()); // und
        mdhd.extend_from_slice(&[0u8; 2]);
        let mut hdlr = vec![0u8; 4];
        hdlr.extend_from_slice(b"vide");
        hdlr.extend_from_slice(&[0u8; 12]);
        hdlr.extend_from_slice(b"VideoHandle\0");

        let vmhd = full(b"vmhd", 0, 1, &[0u8; 8]);
        let dref = full(b"dref", 0, 0, &[&1u32.to_be_bytes()[..], &full(b"url ", 0, 1, &[])].concat());
        let dinf = boxed(b"dinf", &dref);

        let mut entry = vec![0u8; 6];
        entry.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
        entry.extend_from_slice(&[0u8; 16]);
        entry.extend_from_slice(&(self.w as u16).to_be_bytes());
        entry.extend_from_slice(&(self.h as u16).to_be_bytes());
        entry.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        entry.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        entry.extend_from_slice(&[0u8; 4]);
        entry.extend_from_slice(&1u16.to_be_bytes()); // frame_count
        entry.extend_from_slice(&[0u8; 32]); // compressorname
        entry.extend_from_slice(&0x0018u16.to_be_bytes());
        entry.extend_from_slice(&0xffffu16.to_be_bytes());
        let (kind, cfg): (&[u8; 4], &[u8; 4]) = if self.codec == Codec::Avc { (b"avc1", b"avcC") } else { (b"hvc1", b"hvcC") };
        entry.extend_from_slice(&boxed(cfg, &self.config));
        let stsd = full(b"stsd", 0, 0, &[&1u32.to_be_bytes()[..], &boxed(kind, &entry)].concat());

        // times: runs of equal deltas
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for &d in deltas {
            match runs.last_mut() {
                Some((n, dd)) if *dd == d => *n += 1,
                _ => runs.push((1, d)),
            }
        }
        let mut stts = (runs.len() as u32).to_be_bytes().to_vec();
        for (n, d) in runs {
            stts.extend_from_slice(&n.to_be_bytes());
            stts.extend_from_slice(&d.to_be_bytes());
        }
        let mut stss = (self.keys.len() as u32).to_be_bytes().to_vec();
        for k in &self.keys {
            stss.extend_from_slice(&k.to_be_bytes());
        }
        let mut stsz = 0u32.to_be_bytes().to_vec();
        stsz.extend_from_slice(&(self.sizes.len() as u32).to_be_bytes());
        for s in &self.sizes {
            stsz.extend_from_slice(&s.to_be_bytes());
        }
        // one chunk holds every sample
        let stsc = [1u32, 1, self.sizes.len() as u32, 1].iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<u8>>();
        let co64 = [&1u32.to_be_bytes()[..], &MDAT_DATA_AT.to_be_bytes()].concat();
        let stbl = boxed(
            b"stbl",
            &[
                stsd,
                full(b"stts", 0, 0, &stts),
                full(b"stss", 0, 0, &stss),
                full(b"stsz", 0, 0, &stsz),
                full(b"stsc", 0, 0, &stsc),
                full(b"co64", 0, 0, &co64),
            ]
            .concat(),
        );
        let minf = boxed(b"minf", &[vmhd, dinf, stbl].concat());
        let mdia = boxed(b"mdia", &[full(b"mdhd", 1, 0, &mdhd), full(b"hdlr", 0, 0, &hdlr), minf].concat());
        let trak = boxed(b"trak", &[full(b"tkhd", 1, 3, &tkhd), edts, mdia].concat());
        boxed(b"moov", &[full(b"mvhd", 1, 0, &mvhd), trak].concat())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_too_long_after_the_one_before_is_refused() {
        let p = std::env::temp_dir().join(format!("easyscanner-mp4-{}.mp4", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let mut m = Mp4Writer::create(&p, Codec::Avc, 16, 16, vec![1, 0x42, 0, 0x1e, 0xff, 0xe0, 0]).unwrap();
        m.add(&[0, 0, 0, 1, 0x65], 1_000, true).unwrap();
        assert!(m.add(&[0, 0, 0, 1, 0x41], 1_000 + u32::MAX as i64 + 1, false).is_err());
        assert!(m.add(&[0, 0, 0, 1, 0x41], i64::MIN, false).is_err());
        m.add(&[0, 0, 0, 1, 0x41], 1_000 + u32::MAX as i64, false).unwrap();
        m.finish().unwrap();
        let _ = std::fs::remove_file(&p);
    }
}
