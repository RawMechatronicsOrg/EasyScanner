//! The phone's encoded video as the stream carries it (docs/STREAM.md,
//! `FRAME` and `CODEC_CONFIG`): H.264 or HEVC access units in Annex B, start
//! codes included, and the parameter sets they need. What the host does with
//! them: split them into NAL units, find the parameter sets, write the
//! decoder configuration an MP4 sample entry carries (`avcC`, `hvcC`), and
//! turn an access unit into an MP4 sample (each NAL unit behind its 4-byte
//! length).

/// The video codec of a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Avc,
    Hevc,
}

impl Codec {
    /// By the MIME type the camera block names (`video/avc`, `video/hevc`).
    pub fn from_mime(mime: &str) -> Option<Codec> {
        match mime {
            "video/avc" => Some(Codec::Avc),
            "video/hevc" => Some(Codec::Hevc),
            _ => None,
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            Codec::Avc => "video/avc",
            Codec::Hevc => "video/hevc",
        }
    }

    /// FFmpeg's name of the raw elementary stream.
    pub fn ffmpeg_format(self) -> &'static str {
        match self {
            Codec::Avc => "h264",
            Codec::Hevc => "hevc",
        }
    }

    /// A NAL unit's type (its header without the start code).
    pub fn nal_type(self, nal: &[u8]) -> u8 {
        match (self, nal.first()) {
            (_, None) => 0xff,
            (Codec::Avc, Some(b)) => b & 0x1f,
            (Codec::Hevc, Some(b)) => (b >> 1) & 0x3f,
        }
    }

    /// A NAL unit of a picture's slices (VCL).
    pub fn is_slice(self, nal: &[u8]) -> bool {
        let t = self.nal_type(nal);
        match self {
            Codec::Avc => (1..=5).contains(&t),
            Codec::Hevc => t <= 31,
        }
    }

    /// Matroska's name of the codec, whose `CodecPrivate` is the `avcC` or `hvcC`.
    pub fn matroska_id(self) -> &'static str {
        match self {
            Codec::Avc => "V_MPEG4/ISO/AVC",
            Codec::Hevc => "V_MPEGH/ISO/HEVC",
        }
    }
}

/// What an access unit holds of a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Picture {
    /// Its first slice is a picture's first: a unit a decoder makes a frame of.
    Starts,
    /// Slices, the first of them not a picture's first: the rest of a picture begun before.
    Continues,
    /// No slice at all (nothing, or parameter sets and SEI alone).
    None,
}

/// What `au` (Annex B) holds of a picture, by its first slice: for H.264
/// its `first_mb_in_slice` is 0, for HEVC its `first_slice_segment_in_pic_flag`
/// is set, the first bit after the NAL header either way.
pub fn picture(codec: Codec, au: &[u8]) -> Picture {
    let Some(first) = nals(au).into_iter().find(|n| codec.is_slice(n)) else { return Picture::None };
    let header = if codec == Codec::Avc { 1 } else { 2 };
    match first.get(header) {
        Some(b) if b & 0x80 != 0 => Picture::Starts,
        _ => Picture::Continues,
    }
}

/// The NAL units of Annex B data, each without its start code.
pub fn nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &s) in starts.iter().enumerate() {
        let mut e = starts.get(k + 1).map_or(data.len(), |&n| n - 3);
        // the zero byte of a 4-byte start code, and trailing zeros, belong to no unit
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        if e > s {
            out.push(&data[s..e]);
        }
    }
    out
}

/// The parameter sets of a stream: VPS (HEVC), SPS and PPS, each a NAL unit
/// without its start code, the newest of each id last.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParamSets {
    pub vps: Vec<Vec<u8>>,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
}

impl ParamSets {
    /// The parameter sets in `data` (Annex B), as a set: `None` when it holds none.
    pub fn from_annexb(codec: Codec, data: &[u8]) -> Option<ParamSets> {
        let mut p = ParamSets::default();
        for n in nals(data) {
            match (codec, codec.nal_type(n)) {
                (Codec::Avc, 7) | (Codec::Hevc, 33) => p.sps.push(n.to_vec()),
                (Codec::Avc, 8) | (Codec::Hevc, 34) => p.pps.push(n.to_vec()),
                (Codec::Hevc, 32) => p.vps.push(n.to_vec()),
                _ => {}
            }
        }
        (!p.sps.is_empty() || !p.pps.is_empty() || !p.vps.is_empty()).then_some(p)
    }

    /// `newer`'s sets in place of those of their kind, the others kept: a
    /// `CODEC_CONFIG` of an SPS alone keeps the PPS (and VPS) before it.
    pub fn merge(&mut self, newer: ParamSets) {
        if !newer.vps.is_empty() {
            self.vps = newer.vps;
        }
        if !newer.sps.is_empty() {
            self.sps = newer.sps;
        }
        if !newer.pps.is_empty() {
            self.pps = newer.pps;
        }
    }

    /// `newer` merged into `sets`, or `sets` when there were none.
    pub fn merge_into(sets: &mut Option<ParamSets>, newer: ParamSets) {
        match sets {
            Some(p) => p.merge(newer),
            None => *sets = Some(newer),
        }
    }

    /// Enough to decode: an SPS and a PPS, and for HEVC a VPS.
    pub fn complete(&self, codec: Codec) -> bool {
        !self.sps.is_empty() && !self.pps.is_empty() && (codec == Codec::Avc || !self.vps.is_empty())
    }

    /// Annex B, start codes included: what goes before a key frame that lacks them.
    pub fn annexb(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for n in self.vps.iter().chain(&self.sps).chain(&self.pps) {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(n);
        }
        out
    }

    /// The MP4 sample entry's decoder configuration: the payload of `avcC`
    /// (ISO/IEC 14496-15 5.3.3.1) or `hvcC` (8.3.3.1). `None` without a
    /// complete set.
    pub fn config_record(&self, codec: Codec) -> Option<Vec<u8>> {
        if !self.complete(codec) {
            return None;
        }
        match codec {
            Codec::Avc => self.avcc(),
            Codec::Hevc => self.hvcc(),
        }
    }

    fn avcc(&self) -> Option<Vec<u8>> {
        let sps = self.sps.last()?;
        if sps.len() < 4 {
            return None;
        }
        let mut b = vec![1, sps[1], sps[2], sps[3], 0xff, 0xe0 | self.sps.len().min(31) as u8];
        for s in self.sps.iter().take(31) {
            b.extend_from_slice(&(s.len() as u16).to_be_bytes());
            b.extend_from_slice(s);
        }
        b.push(self.pps.len().min(255) as u8);
        for p in self.pps.iter().take(255) {
            b.extend_from_slice(&(p.len() as u16).to_be_bytes());
            b.extend_from_slice(p);
        }
        // the High profiles add the chroma format and bit depths (14496-15 5.3.3.1.2), 4:2:0 at 8 bits where the SPS cannot be read
        if matches!(sps[1], 100 | 110 | 122 | 144) {
            let i = sps_info(Codec::Avc, sps);
            let (chroma, luma, chroma_depth) = i.map_or((1, 8, 8), |i| (i.chroma_format_idc, i.bit_depth_luma, i.bit_depth_chroma));
            b.extend_from_slice(&[0xfc | (chroma & 3), 0xf8 | (luma.saturating_sub(8) & 7), 0xf8 | (chroma_depth.saturating_sub(8) & 7), 0]);
        }
        Some(b)
    }

    fn hvcc(&self) -> Option<Vec<u8>> {
        let info = sps_info(Codec::Hevc, self.sps.last()?);
        let (chroma, luma, chroma_depth) = info.map_or((1, 8, 8), |i| (i.chroma_format_idc, i.bit_depth_luma, i.bit_depth_chroma));
        // the profile, tier and level from the SPS: they follow its first byte, byte-aligned
        let sps = rbsp(self.sps.last()?.get(2..)?);
        if sps.len() < 13 {
            return None;
        }
        let sub_layers = ((sps[0] >> 1) & 0x07) + 1;
        let nested = sps[0] & 1;
        let mut b = vec![1, sps[1]];
        b.extend_from_slice(&sps[2..6]); // general_profile_compatibility_flags
        b.extend_from_slice(&sps[6..12]); // general_constraint_indicator_flags
        b.push(sps[12]); // general_level_idc
        b.extend_from_slice(&[0xf0, 0x00]); // min_spatial_segmentation_idc 0
        b.push(0xfc); // parallelismType 0
        // the chroma format and bit depths, from the SPS (4:2:0 at 8 bits where it cannot be read)
        b.push(0xfc | (chroma & 3));
        b.push(0xf8 | (luma.saturating_sub(8) & 7));
        b.push(0xf8 | (chroma_depth.saturating_sub(8) & 7));
        b.extend_from_slice(&[0, 0]); // avgFrameRate unknown
        b.push((sub_layers << 3) | (nested << 2) | 3); // constantFrameRate 0, lengthSizeMinusOne 3
        b.push(3);
        for (ty, set) in [(32u8, &self.vps), (33, &self.sps), (34, &self.pps)] {
            b.push(0x80 | ty); // array_completeness 1
            b.extend_from_slice(&(set.len() as u16).to_be_bytes());
            for n in set {
                b.extend_from_slice(&(n.len() as u16).to_be_bytes());
                b.extend_from_slice(n);
            }
        }
        Some(b)
    }
}

/// What a sequence parameter set says of the pictures, as far as the host needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpsInfo {
    /// The picture's size after cropping.
    pub width: u32,
    pub height: u32,
    pub profile_idc: u8,
    /// 0 monochrome, 1 4:2:0, 2 4:2:2, 3 4:4:4.
    pub chroma_format_idc: u8,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
}

/// The bits of an RBSP, read from the most significant; `None` past its end.
struct Bits<'a> {
    b: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Option<u32> {
        let byte = *self.b.get(self.at / 8)?;
        let v = (byte >> (7 - self.at % 8)) & 1;
        self.at += 1;
        Some(v as u32)
    }

    fn bits(&mut self, n: u32) -> Option<u32> {
        (0..n).try_fold(0u32, |v, _| Some((v << 1) | self.bit()?))
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        self.at += n;
        (self.at <= self.b.len() * 8).then_some(())
    }

    /// `ue(v)`, at most 32 bits of value.
    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some(((1u64 << zeros) - 1 + self.bits(zeros)? as u64).min(u32::MAX as u64) as u32)
    }

    fn se(&mut self) -> Option<i64> {
        let k = self.ue()? as i64;
        Some(if k % 2 == 1 { (k + 1) / 2 } else { -(k / 2) })
    }
}

/// What `sps` (a NAL unit without its start code) says, or `None` when it
/// cannot be read.
pub fn sps_info(codec: Codec, sps: &[u8]) -> Option<SpsInfo> {
    match codec {
        Codec::Avc => avc_sps(&rbsp(sps.get(1..)?)),
        Codec::Hevc => hevc_sps(&rbsp(sps.get(2..)?)),
    }
}

/// H.264 7.3.2.1.1.
fn avc_sps(b: &[u8]) -> Option<SpsInfo> {
    let mut r = Bits { b, at: 0 };
    let profile_idc = r.bits(8)? as u8;
    r.skip(16)?; // constraint flags, level_idc
    r.ue()?; // seq_parameter_set_id
    let (mut chroma, mut depth_l, mut depth_c, mut separate) = (1u32, 8u32, 8u32, false);
    if matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        chroma = r.ue()?;
        if chroma == 3 {
            separate = r.bit()? == 1;
        }
        depth_l = r.ue()? + 8;
        depth_c = r.ue()? + 8;
        r.skip(1)?; // qpprime_y_zero_transform_bypass_flag
        if r.bit()? == 1 {
            for i in 0..if chroma == 3 { 12 } else { 8 } {
                if r.bit()? == 1 {
                    let size = if i < 6 { 16 } else { 64 };
                    let (mut last, mut next) = (8i64, 8i64);
                    for _ in 0..size {
                        if next != 0 {
                            next = (last + r.se()? + 256) % 256;
                        }
                        last = if next == 0 { last } else { next };
                    }
                }
            }
        }
    }
    r.ue()?; // log2_max_frame_num_minus4
    match r.ue()? {
        0 => {
            r.ue()?;
        }
        1 => {
            r.skip(1)?;
            r.se()?;
            r.se()?;
            for _ in 0..r.ue()?.min(255) {
                r.se()?;
            }
        }
        _ => {}
    }
    r.ue()?; // max_num_ref_frames
    r.skip(1)?;
    let w_mbs = r.ue()? as u64 + 1;
    let h_units = r.ue()? as u64 + 1;
    let frame_mbs_only = r.bit()? as u64;
    if frame_mbs_only == 0 {
        r.skip(1)?;
    }
    r.skip(1)?; // direct_8x8_inference_flag
    let (sub_w, sub_h) = match (chroma, separate) {
        (0, _) | (3, true) => (1, 1),
        (1, _) => (2, 2),
        (2, _) => (2, 1),
        _ => (1, 1),
    };
    let crop = if r.bit()? == 1 { [r.ue()?, r.ue()?, r.ue()?, r.ue()?].map(u64::from) } else { [0; 4] };
    let (unit_x, unit_y) = (sub_w, sub_h * (2 - frame_mbs_only));
    let width = (w_mbs * 16).checked_sub(unit_x * (crop[0] + crop[1]))?;
    let height = ((2 - frame_mbs_only) * h_units * 16).checked_sub(unit_y * (crop[2] + crop[3]))?;
    Some(SpsInfo {
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        profile_idc,
        chroma_format_idc: chroma.min(3) as u8,
        bit_depth_luma: depth_l.min(255) as u8,
        bit_depth_chroma: depth_c.min(255) as u8,
    })
}

/// HEVC 7.3.2.2.1.
fn hevc_sps(b: &[u8]) -> Option<SpsInfo> {
    let mut r = Bits { b, at: 0 };
    r.skip(4)?; // sps_video_parameter_set_id
    let sub_layers = r.bits(3)?;
    r.skip(1)?;
    // profile_tier_level: the general part, then each sub-layer's
    r.skip(2 + 1)?;
    let profile_idc = r.bits(5)? as u8;
    r.skip(32 + 48 + 8)?;
    let mut present = Vec::new();
    for _ in 0..sub_layers {
        present.push((r.bit()?, r.bit()?));
    }
    if sub_layers > 0 {
        r.skip(2 * (8 - sub_layers as usize))?;
    }
    for (profile, level) in present {
        r.skip(88 * profile as usize + 8 * level as usize)?;
    }
    r.ue()?; // sps_seq_parameter_set_id
    let chroma = r.ue()?;
    let separate = chroma == 3 && r.bit()? == 1;
    let w = r.ue()? as u64;
    let h = r.ue()? as u64;
    let (sub_w, sub_h) = match (chroma, separate) {
        (1, _) => (2, 2),
        (2, _) => (2, 1),
        _ => (1, 1),
    };
    let crop = if r.bit()? == 1 { [r.ue()?, r.ue()?, r.ue()?, r.ue()?].map(u64::from) } else { [0; 4] };
    let depth_l = r.ue()? + 8;
    let depth_c = r.ue()? + 8;
    Some(SpsInfo {
        width: u32::try_from(w.checked_sub(sub_w * (crop[0] + crop[1]))?).ok()?,
        height: u32::try_from(h.checked_sub(sub_h * (crop[2] + crop[3]))?).ok()?,
        profile_idc,
        chroma_format_idc: chroma.min(3) as u8,
        bit_depth_luma: depth_l.min(255) as u8,
        bit_depth_chroma: depth_c.min(255) as u8,
    })
}

/// A NAL unit's payload with its emulation prevention bytes taken out.
fn rbsp(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &b in nal {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// The access unit holds an SPS (and for HEVC a VPS): a key frame that
/// carries its own parameter sets.
pub fn has_parameter_sets(codec: Codec, au: &[u8]) -> bool {
    ParamSets::from_annexb(codec, au).is_some_and(|p| !p.sps.is_empty() && (codec == Codec::Avc || !p.vps.is_empty()))
}

/// An access unit as an MP4 sample: each NAL unit behind its length, 4
/// bytes big-endian. Access unit delimiters are left out, as MP4 has its own
/// sample boundaries.
pub fn to_sample(codec: Codec, au: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(au.len() + 16);
    for n in nals(au) {
        let ty = codec.nal_type(n);
        if (codec == Codec::Avc && ty == 9) || (codec == Codec::Hevc && ty == 35) {
            continue;
        }
        out.extend_from_slice(&(n.len() as u32).to_be_bytes());
        out.extend_from_slice(n);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nal_units_are_found_by_their_start_codes() {
        let au = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 4, 5, 0, 0];
        assert_eq!(nals(&au), vec![&[0x67, 1, 2][..], &[0x68, 3], &[0x65, 4, 5]]);
        assert!(nals(&[0, 0, 0]).is_empty());
        let p = ParamSets::from_annexb(Codec::Avc, &au).unwrap();
        assert_eq!((p.sps.len(), p.pps.len()), (1, 1));
        assert!(has_parameter_sets(Codec::Avc, &au));
        assert_eq!(to_sample(Codec::Avc, &au)[..8], [0, 0, 0, 3, 0x67, 1, 2, 0]);
        assert_eq!(to_sample(Codec::Avc, &[0, 0, 0, 1, 9, 0xf0, 0, 0, 1, 0x41, 7]), [0, 0, 0, 2, 0x41, 7], "the AUD is left out");
    }

    #[test]
    fn an_sps_says_the_size_of_its_pictures() {
        // High, 4:2:0, 8 bits, 120 x 68 macroblocks cropped by 8 rows at the bottom
        let hd = [0x67, 0x64, 0x00, 0x33, 0xac, 0xb4, 0x03, 0xc0, 0x11, 0x3f, 0x2a];
        let i = sps_info(Codec::Avc, &hd).unwrap();
        assert_eq!((i.width, i.height, i.profile_idc, i.chroma_format_idc, i.bit_depth_luma, i.bit_depth_chroma), (1920, 1080, 100, 1, 8, 8));
        // Baseline, 1024 x 1024 macroblocks: what a hostile phone may say
        let huge = [0x67, 0x42, 0x00, 0x33, 0xda, 0x00, 0x10, 0x00, 0x00, 0x80, 0x19];
        assert_eq!(sps_info(Codec::Avc, &huge).map(|i| (i.width, i.height)), Some((16384, 16384)));
        // cut short, or nothing: not read, and no panic
        for n in 0..hd.len() - 1 {
            let _ = sps_info(Codec::Avc, &hd[..n]);
            let _ = sps_info(Codec::Hevc, &hd[..n]);
        }
        assert_eq!(picture(Codec::Avc, &[0, 0, 0, 1, 0x65, 0x88]), Picture::Starts);
        assert_eq!(picture(Codec::Avc, &[0, 0, 0, 1, 0x41, 0x40]), Picture::Continues);
        assert_eq!(picture(Codec::Avc, &[0, 0, 0, 1, 0x06, 0x05]), Picture::None);
        assert_eq!(picture(Codec::Hevc, &[0, 0, 0, 1, 0x26, 0x01, 0xaf]), Picture::Starts);
        assert_eq!(picture(Codec::Avc, &[]), Picture::None);
    }

    #[test]
    fn the_decoder_configuration_records() {
        let p = ParamSets { vps: vec![], sps: vec![vec![0x67, 0x64, 0x00, 0x28, 0xac]], pps: vec![vec![0x68, 0xee, 0x3c, 0x80]] };
        // High profile: the chroma format and bit depths follow (an SPS cut short: 4:2:0 at 8 bits)
        assert_eq!(
            p.config_record(Codec::Avc).unwrap(),
            [1, 0x64, 0, 0x28, 0xff, 0xe1, 0, 5, 0x67, 0x64, 0, 0x28, 0xac, 1, 0, 4, 0x68, 0xee, 0x3c, 0x80, 0xfd, 0xf8, 0xf8, 0]
        );
        let baseline = ParamSets { vps: vec![], sps: vec![vec![0x67, 0x42, 0x00, 0x28, 0xac]], pps: p.pps.clone() };
        assert_eq!(baseline.config_record(Codec::Avc).unwrap().len(), 20, "no extension for Baseline");
        // merged: an SPS alone keeps the PPS before it
        let mut m = p.clone();
        m.merge(ParamSets { vps: vec![], sps: vec![vec![0x67, 0x64, 0x00, 0x29]], pps: vec![] });
        assert_eq!((m.sps[0][3], m.pps.len()), (0x29, 1));
        assert!(p.config_record(Codec::Hevc).is_none(), "HEVC needs a VPS");
        // an HEVC SPS: header, then vps id 0, one sub-layer, nested; Main profile, level 4.1 (an emulation prevention byte inside)
        let sps = vec![0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0, 0, 3, 0, 0, 0, 0x7b, 0xa0];
        let p = ParamSets { vps: vec![vec![0x40, 0x01, 0x0c]], sps: vec![sps], pps: vec![vec![0x44, 0x01, 0xc1]] };
        let h = p.config_record(Codec::Hevc).unwrap();
        assert_eq!(&h[..13], &[1, 0x01, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 0x7b]);
        assert_eq!(&h[16..19], &[0xfd, 0xf8, 0xf8], "4:2:0, 8 bits: the SPS is cut short");
        assert_eq!(h[21], (1 << 3) | (1 << 2) | 3);
        assert_eq!(h[22], 3, "three arrays");
        assert_eq!(&h[23..26], &[0xa0, 0, 1]);
    }
}
