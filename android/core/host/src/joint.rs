//! What both phones saw of one flash, joined (docs/TWO_PHONES.md): one pose of
//! the rig, one cloud from both lasers' lines, and what the two pictures say
//! together.
//!
//! [`Joint`] is given every frame of both phones after its own engine and
//! tracker have had it, in each phone's order, whichever comes first. It works
//! on a thread of its own, so that no engine waits for it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use easyscanner_engine::{FrameMeta, YuvFrame};
use easyscanner_track::board::Shape;
use scan_algo::geom::Pose;
use serde_json::{Value, json};

use crate::boardless::Parts;
use crate::refine::When;
use crate::rig::Rig;

#[derive(Clone, Debug)]
pub struct Options {
    pub rig: Rig,
    /// When the frames are fitted to each other ([`crate::refine`]).
    pub adjust: When,
    /// Every call is worked off before it returns: a replay is then the same every time.
    pub wait: bool,
}

/// What one phone's engine and tracker made of a frame.
pub struct Seen<'a> {
    /// [`crate::rig::A`] or [`crate::rig::B`].
    pub eye: usize,
    /// The number of the flash that lit it: the other phone's frame of this moment has the same. `None`: not known, or none did.
    pub n: Option<i64>,
    /// The flash's moment on a's camera clock.
    pub t_ns: Option<i64>,
    /// The frame's own time on its own camera's clock.
    pub ts_ns: i64,
    pub meta: FrameMeta,
    /// The whole result, as [`crate::boardless`] left it.
    pub out: &'a [f32],
    pub frame: &'a YuvFrame<'a>,
    /// What [`crate::boardless::Boardless`] says of its parts, of the board moved and of the print, after this frame.
    pub parts: Parts,
    pub doubt: Option<i64>,
    pub shape: Option<Arc<Shape>>,
}

pub struct Joint {}

impl Joint {
    /// `dir`: where its files go (`<pair>/joint`). `engines`: the two engines' folders, with their calibrations. `configs`: what
    /// each was configured with.
    pub fn new(o: Options, dir: &Path, engines: [PathBuf; 2], configs: [&Value; 2]) -> Result<Joint, String> {
        let _ = (o, dir, engines, configs);
        Ok(Joint {})
    }

    /// The samples an engine was given.
    pub fn imu(&self, eye: usize, kind: i32, ts: &[i64], xyz: &[f32]) {
        let _ = (eye, kind, ts, xyz);
    }

    pub fn frame(&self, s: Seen) {
        let _ = s;
    }

    /// The phone gives no frames any more: nothing waits for it.
    pub fn gone(&self, eye: usize) {
        let _ = eye;
    }

    pub fn back(&self, eye: usize) {
        let _ = eye;
    }

    /// A command both engines ran, and their answers; what there is to say of it here.
    pub fn after(&self, code: i32, arg: &str, answers: [&str; 2]) -> Option<String> {
        let _ = (code, arg, answers);
        None
    }

    /// The other phone's pose of flash `n`, carried over to `eye`'s camera, and how far off it may be, mm: for a tracker that has
    /// lost its way. `None` where it has none.
    pub fn from_the_other(&self, eye: usize, n: i64) -> Option<(Pose, f64)> {
        let _ = (eye, n);
        None
    }

    /// The cloud so far, x, y, z (mm, the board's) and level of each dot, when it is another than number `have`.
    pub fn cloud(&self, have: u64) -> Option<(u64, Vec<[f32; 4]>)> {
        let _ = have;
        None
    }

    /// How it goes, for a program that watches.
    pub fn status(&self) -> Value {
        json!({})
    }

    /// What there is to tell a person since the last time.
    pub fn said(&self) -> Vec<String> {
        Vec::new()
    }

    /// The end: what to say of it.
    pub fn close(self) -> Vec<String> {
        Vec::new()
    }
}
