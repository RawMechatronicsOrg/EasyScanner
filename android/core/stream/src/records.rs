//! The records a phone's sensors give, as a capture files them
//! (docs/CAPTURE.md) and a stream carries them (docs/STREAM.md): the frame
//! record of a film's sidecar, which is also a `FRAME`'s record, and the
//! still's line of `stills.jsonl`, which without `n` and `file` is a
//! `STILL`'s object. The clock exchange's `x` line is [`crate::clock::Exchange`];
//! the IMU files are imu.v1, read by `scan_algo::imu_record`.
//!
//! The types read what the documents define and the app writes, for the
//! host and, later, an iOS writer: every struct is `#[serde(default)]` and
//! none denies unknown fields, so a key a reader does not know is skipped and
//! a key a writer leaves out is `None`.

use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

/// A number as JSON has it, a whole one without its `.0`: what the phone
/// writes as an integer (a frame rate, an ISO) is written back as one.
pub fn whole<S: Serializer>(v: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
    match v {
        Some(x) if x.fract() == 0.0 && x.abs() < 9.0e15 => s.serialize_i64(*x as i64),
        Some(x) => s.serialize_f64(*x),
        None => s.serialize_none(),
    }
}

/// `video_NNNN.json`: one record per frame of its MP4, in the MP4's order.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Sidecar {
    pub chunk: u32,
    pub file: String,
    pub codec: Option<String>,
    pub size: Option<[u32; 2]>,
    pub frames: Vec<FrameRecord>,
}

/// A frame's record (docs/HOSTED.md, "video_NNNN.json"): a sidecar's line,
/// and a `FRAME`'s record.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct FrameRecord {
    /// `SENSOR_TIMESTAMP`, camera clock.
    pub ts_ns: i64,
    pub frame_number: Option<i64>,
    pub exposure_ns: Option<i64>,
    pub iso: Option<f64>,
    pub skew_ns: Option<i64>,
    pub duration_ns: Option<i64>,
    pub focus_diopters: Option<f64>,
    pub physical_id: Option<String>,
    pub focal_length_mm: Option<f64>,
    pub lens_state: Option<String>,
    pub intrinsic: Option<[f64; 5]>,
}

/// One line of `stills.jsonl` (docs/CAPTURE.md, "Stills").
#[derive(Deserialize, Serialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Still {
    pub n: u32,
    pub file: String,
    pub ts_ns: i64,
    pub w: u32,
    pub h: u32,
    pub bytes: Option<u64>,
    pub sha256: Option<String>,
    pub exposure_ns: Option<i64>,
    #[serde(serialize_with = "whole")]
    pub iso: Option<f64>,
    pub focus_diopters: Option<f64>,
    pub physical_id: Option<String>,
    /// `timestamp` or `order`.
    pub paired: Option<String>,
    pub same_request: Option<bool>,
    pub id: Option<String>,
    /// Absent where the app's calibration does not hold at the still's focus.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intrinsics: Option<Value>,
    /// Hosted: the shot record as the phone gave it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shot: Option<Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_whole_number_is_written_without_its_fraction() {
        let s = Still { n: 1, file: "still_0001.jpg".into(), iso: Some(400.0), ..Still::default() };
        let line = serde_json::to_string(&s).unwrap();
        assert!(line.contains(r#""iso":400,"#), "{line}");
        assert!(!line.contains("intrinsics") && !line.contains("shot"), "{line}");
        assert!(serde_json::to_string(&Still { iso: Some(400.5), ..s.clone() }).unwrap().contains(r#""iso":400.5,"#));
        assert_eq!(serde_json::from_str::<Still>(&line).unwrap(), s);
    }

    #[test]
    fn a_record_takes_what_it_knows_and_skips_the_rest() {
        let r: FrameRecord = serde_json::from_str(r#"{"ts_ns":5,"skew_ns":null,"exposure_ns":8000000,"camera":"back","lens_position":0.4}"#).unwrap();
        assert_eq!(r, FrameRecord { ts_ns: 5, exposure_ns: Some(8_000_000), ..FrameRecord::default() });
    }
}
