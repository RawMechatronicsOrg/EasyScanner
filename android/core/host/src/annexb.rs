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

    /// An access unit delimiter, start code included: written after each
    /// access unit fed to a decoder, it tells FFmpeg's parser that the unit
    /// is complete, so the frame is decoded without waiting for the next.
    pub fn aud(self) -> &'static [u8] {
        match self {
            // primary_pic_type 7 (any slice type), then the stop bit
            Codec::Avc => &[0, 0, 0, 1, 0x09, 0xf0],
            // type 35, layer 0, temporal id 1; pic_type 2 (I, P, B), then the stop bit
            Codec::Hevc => &[0, 0, 0, 1, 0x46, 0x01, 0x50],
        }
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
        Some(b)
    }

    fn hvcc(&self) -> Option<Vec<u8>> {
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
        b.push(0xfd); // chroma_format_idc 1 (4:2:0)
        b.push(0xf8); // bit_depth_luma_minus8 0
        b.push(0xf8); // bit_depth_chroma_minus8 0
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
    fn the_decoder_configuration_records() {
        let p = ParamSets { vps: vec![], sps: vec![vec![0x67, 0x64, 0x00, 0x28, 0xac]], pps: vec![vec![0x68, 0xee, 0x3c, 0x80]] };
        assert_eq!(
            p.config_record(Codec::Avc).unwrap(),
            [1, 0x64, 0, 0x28, 0xff, 0xe1, 0, 5, 0x67, 0x64, 0, 0x28, 0xac, 1, 0, 4, 0x68, 0xee, 0x3c, 0x80]
        );
        assert!(p.config_record(Codec::Hevc).is_none(), "HEVC needs a VPS");
        // an HEVC SPS: header, then vps id 0, one sub-layer, nested; Main profile, level 4.1 (an emulation prevention byte inside)
        let sps = vec![0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0, 0, 3, 0, 0, 0, 0x7b, 0xa0];
        let p = ParamSets { vps: vec![vec![0x40, 0x01, 0x0c]], sps: vec![sps], pps: vec![vec![0x44, 0x01, 0xc1]] };
        let h = p.config_record(Codec::Hevc).unwrap();
        assert_eq!(&h[..13], &[1, 0x01, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 0x7b]);
        assert_eq!(h[21], (1 << 3) | (1 << 2) | 3);
        assert_eq!(h[22], 3, "three arrays");
        assert_eq!(&h[23..26], &[0xa0, 0, 1]);
    }
}
